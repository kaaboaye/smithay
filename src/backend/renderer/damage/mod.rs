//! Helper for effective output damage tracking
//!
//! # Why use this implementation
//!
//! The [`OutputDamageTracker`] in combination with the [`RenderElement`] trait
//! can help you to reduce resource consumption by tracking what elements have
//! been damaged and only redraw the damaged parts on an output.
//!
//! It does so by keeping track of the last used [`CommitCounter`] for all provided
//! [`RenderElement`]s and queries the element for new damage on each call to [`render_output`](OutputDamageTracker::render_output) or [`damage_output`](OutputDamageTracker::damage_output).
//!
//! Additionally the damage tracker will automatically generate damage in the following situations:
//! - Current geometry for elements entering the output
//! - Current and last known geometry for moved elements (includes z-index changes)
//! - Last known geometry for elements no longer present
//!
//! Elements fully occluded by opaque regions as defined by elements higher in the stack are skipped.
//! The actual action taken by the damage tracker can be inspected from the returned [`RenderElementStates`].
//!
//! You can initialize it with a static output by using [`OutputDamageTracker::new`] or
//! allow it to track a specific [`Output`] with [`OutputDamageTracker::from_output`].
//!
//! See the [`renderer::element`](crate::backend::renderer::element) module for more information
//! about how to use [`RenderElement`].
//!
//! # How to use it
//!
//! ```no_run
//! # use smithay::{
//! #     backend::renderer::{Color32F, DebugFlags, Frame, ImportMem, Renderer, Texture, TextureFilter, sync::SyncPoint, test::{DummyRenderer, DummyFramebuffer}},
//! #     utils::{Buffer, Physical, Rectangle, Size},
//! # };
//! use smithay::{
//!     backend::{
//!         allocator::Fourcc,
//!         renderer::{
//!             damage::OutputDamageTracker,
//!             element::{
//!                 Kind,
//!                 memory::{MemoryRenderBuffer, MemoryRenderBufferRenderElement},
//!             }
//!         },
//!     },
//!     utils::{Point, Transform},
//! };
//! use std::time::{Duration, Instant};
//!
//! const WIDTH: i32 = 10;
//! const HEIGHT: i32 = 10;
//! # let mut renderer = DummyRenderer::default();
//! # let mut framebuffer = DummyFramebuffer;
//! # let buffer_age = 0;
//!
//! // Initialize a new damage tracker for a static output
//! let mut damage_tracker = OutputDamageTracker::new((800, 600), 1.0, Transform::Normal);
//!
//! // Initialize a buffer to render
//! let mut memory_buffer = MemoryRenderBuffer::new(Fourcc::Argb8888, (WIDTH, HEIGHT), 1, Transform::Normal, None);
//!
//! let mut last_update = Instant::now();
//!
//! loop {
//!     let now = Instant::now();
//!     if now.duration_since(last_update) >= Duration::from_secs(3) {
//!         let mut render_context = memory_buffer.render();
//!
//!         render_context.draw(|_buffer| {
//!             // Update the changed parts of the buffer
//!
//!             // Return the updated parts
//!             Result::<_, ()>::Ok(vec![Rectangle::from_size((WIDTH, HEIGHT).into())])
//!         });
//!
//!         last_update = now;
//!     }
//!
//!     // Create a render element from the buffer
//!     let location = Point::from((100.0, 100.0));
//!     let render_element =
//!         MemoryRenderBufferRenderElement::from_buffer(&mut renderer, location, &memory_buffer, None, None, None, Kind::Unspecified)
//!         .expect("Failed to upload memory to gpu");
//!
//!     // Render the output
//!     damage_tracker
//!         .render_output(
//!             &mut renderer,
//!             &mut framebuffer,
//!             buffer_age,
//!             &[render_element],
//!             [0.8, 0.8, 0.9, 1.0],
//!         )
//!         .expect("failed to render the output");
//! }
//! ```

use std::{
    collections::{HashMap, VecDeque},
    ops::Range,
    sync::Once,
};

use indexmap::IndexMap;
use smallvec::{SmallVec, smallvec};
use tracing::{info_span, instrument, trace, warn};

use crate::{
    backend::renderer::{Frame, element::RenderElementPresentationState},
    output::{Output, OutputModeSource, OutputNoMode},
    utils::{Buffer as BufferCoords, Physical, Rectangle, Scale, Size, Transform, user_data::UserDataMap},
};

use super::{
    Color32F,
    element::{Element, Id, IdHasher, RenderElement, RenderElementState, RenderElementStates},
    sync::SyncPoint,
    utils::CommitCounter,
};

use super::{Renderer, Texture};

mod shaper;

use shaper::DamageShaper;

const MAX_AGE: usize = 4;

#[derive(Debug, Clone, Copy)]
struct ElementInstanceState {
    last_src: Rectangle<f64, BufferCoords>,
    last_geometry: Rectangle<i32, Physical>,
    last_transform: Transform,
    last_alpha: f32,
    last_z_index: usize,
    last_is_framebuffer_effect: bool,
}

impl ElementInstanceState {
    #[inline]
    fn matches(
        &self,
        src: Rectangle<f64, BufferCoords>,
        geometry: Rectangle<i32, Physical>,
        transform: Transform,
        alpha: f32,
        z_index: usize,
        is_framebuffer_effect: bool,
    ) -> bool {
        self.last_src == src
            && self.last_geometry == geometry
            && self.last_transform == transform
            && self.last_alpha == alpha
            && self.last_z_index == z_index
            && self.last_is_framebuffer_effect == is_framebuffer_effect
    }
}

#[derive(Debug, Clone)]
struct ElementState {
    last_commit: CommitCounter,
    last_instances: SmallVec<[ElementInstanceState; 1]>,
}

impl ElementState {
    #[inline]
    fn instance_matches(
        &self,
        src: Rectangle<f64, BufferCoords>,
        geometry: Rectangle<i32, Physical>,
        transform: Transform,
        alpha: f32,
        z_index: usize,
        is_framebuffer_effect: bool,
    ) -> bool {
        self.last_instances
            .iter()
            .any(|instance| instance.matches(src, geometry, transform, alpha, z_index, is_framebuffer_effect))
    }
}

#[derive(Debug, Default)]
struct RendererState {
    transform: Option<Transform>,
    size: Option<Size<i32, Physical>>,
    elements: IndexMap<Id, ElementState, IdHasher>,
    effects_cache: HashMap<Id, UserDataMap, IdHasher>,
    old_damage: VecDeque<Vec<Rectangle<i32, Physical>>>,
    opaque_regions: Vec<Rectangle<i32, Physical>>,
    clear_color: Option<Color32F>,
    /// True when the last committed frame had unique element ids and no framebuffer effects, and
    /// `self.opaque_regions`, `self.opaque_regions_index`, and `self.render_element_geometry`
    /// still match that frame.
    fast_path: bool,
    /// Input elements skipped (out of output or fully occluded) during the last fast-path-eligible
    /// frame: `(input_index, id, geometry)`.
    fast_skipped: Vec<(usize, Id, Rectangle<i32, Physical>)>,
    /// Cached `RenderElementStates` from the last fast-path-eligible frame.
    element_render_states: RenderElementStates,
}

/// Damage tracker for a single output
#[derive(Debug)]
pub struct OutputDamageTracker {
    mode: OutputModeSource,
    last_state: RendererState,
    damage_shaper: DamageShaper,
    damage: Vec<Rectangle<i32, Physical>>,
    element_damage: Vec<Rectangle<i32, Physical>>,
    opaque_regions: Vec<Rectangle<i32, Physical>>,
    opaque_regions_index: Vec<Range<usize>>,
    element_damage_index: Vec<usize>,
    element_opaque_regions: Vec<Rectangle<i32, Physical>>,
    element_visible_area_workhouse: Vec<Rectangle<i32, Physical>>,
    /// The geometry of each element to be rendered, by its index among them: asked for once a frame.
    render_element_geometry: Vec<Rectangle<i32, Physical>>,
    skip_unchanged: bool,
    span: tracing::Span,
}

/// Errors thrown by [`OutputDamageTracker::render_output`]
#[derive(thiserror::Error)]
pub enum Error<E: std::error::Error> {
    /// The provided [`Renderer`] returned an error
    #[error(transparent)]
    Rendering(E),
    /// The given [`Output`] has no mode set
    #[error(transparent)]
    OutputNoMode(#[from] OutputNoMode),
}

/// Represents the result from rendering the output
#[derive(Debug)]
pub struct RenderOutputResult<'a> {
    /// Holds the sync point of the rendering operation
    pub sync: SyncPoint,
    /// Holds the damage from the rendering operation
    pub damage: Option<&'a Vec<Rectangle<i32, Physical>>>,
    /// Holds the render element states
    pub states: RenderElementStates,
}

impl RenderOutputResult<'_> {
    fn skipped(states: RenderElementStates) -> Self {
        Self {
            sync: SyncPoint::signaled(),
            damage: None,
            states,
        }
    }
}

impl<E: std::error::Error> std::fmt::Debug for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Rendering(err) => std::fmt::Debug::fmt(err, f),
            Error::OutputNoMode(err) => std::fmt::Debug::fmt(err, f),
        }
    }
}

impl OutputDamageTracker {
    /// Initialize a static [`OutputDamageTracker`]
    pub fn new(
        size: impl Into<Size<i32, Physical>>,
        scale: impl Into<Scale<f64>>,
        transform: Transform,
    ) -> Self {
        Self {
            mode: OutputModeSource::Static {
                size: size.into(),
                scale: scale.into(),
                transform,
            },
            last_state: Default::default(),
            damage_shaper: Default::default(),
            damage: Default::default(),
            element_damage: Default::default(),
            opaque_regions: Default::default(),
            opaque_regions_index: Default::default(),
            element_damage_index: Default::default(),
            element_opaque_regions: Default::default(),
            element_visible_area_workhouse: Default::default(),
            render_element_geometry: Default::default(),
            skip_unchanged: false,
            span: info_span!("renderer_damage"),
        }
    }

    /// Initialize a new [`OutputDamageTracker`] from an [`Output`]
    ///
    /// The renderer will keep track of changes to the [`Output`]
    /// and handle size and scaling changes automatically on the
    /// next call to [`render_output`](OutputDamageTracker::render_output)
    pub fn from_output(output: &Output) -> Self {
        Self {
            mode: OutputModeSource::Auto(output.downgrade()),
            damage_shaper: Default::default(),
            damage: Default::default(),
            element_damage: Default::default(),
            opaque_regions: Default::default(),
            opaque_regions_index: Default::default(),
            element_damage_index: Default::default(),
            element_opaque_regions: Default::default(),
            element_visible_area_workhouse: Default::default(),
            render_element_geometry: Default::default(),
            last_state: Default::default(),
            skip_unchanged: false,
            span: info_span!("renderer_damage", output = output.name()),
        }
    }

    /// Initialize a new [`OutputDamageTracker`] from an [`OutputModeSource`].
    ///
    /// This should only be used when trying to support both static and automatic output mode
    /// sources. For known modes use [`OutputDamageTracker::new`] or
    /// [`OutputDamageTracker::from_output`] instead.
    pub fn from_mode_source(output_mode_source: impl Into<OutputModeSource>) -> Self {
        Self {
            mode: output_mode_source.into(),
            span: info_span!("render_damage"),
            damage_shaper: Default::default(),
            damage: Default::default(),
            element_damage: Default::default(),
            element_opaque_regions: Default::default(),
            opaque_regions: Default::default(),
            opaque_regions_index: Default::default(),
            element_damage_index: Default::default(),
            element_visible_area_workhouse: Default::default(),
            render_element_geometry: Default::default(),
            last_state: Default::default(),
            skip_unchanged: false,
        }
    }

    /// Whether a render with nothing new since the last one leaves an older framebuffer alone (an `age`
    /// above 1), instead of bringing it up to date with the damage of the frames since.
    ///
    /// That is right where the framebuffer is shown only when something changed, as the swapchain of a
    /// monitor, which keeps showing the newest frame: brought up to date, it would show the same picture
    /// again, at the cost of drawing the damage of the frames before once more. It is wrong where a
    /// framebuffer is wanted whole whatever changed, as a copy of an output into a client's buffer.
    ///
    /// Off by default. A framebuffer of unknown contents (`age` 0) is always drawn whole.
    pub fn set_skip_unchanged(&mut self, skip: bool) {
        self.skip_unchanged = skip;
    }

    /// Get the [`OutputModeSource`] of the [`OutputDamageTracker`]
    pub fn mode(&self) -> &OutputModeSource {
        &self.mode
    }

    /// Render this output with the provided [`Renderer`]
    ///
    /// - `elements` for this output in front-to-back order
    #[instrument(level = "trace", parent = &self.span, skip(renderer, framebuffer, elements, clear_color))]
    #[profiling::function]
    pub fn render_output<E, R>(
        &mut self,
        renderer: &mut R,
        framebuffer: &mut R::Framebuffer<'_>,
        age: usize,
        elements: &[E],
        clear_color: impl Into<Color32F>,
    ) -> Result<RenderOutputResult<'_>, Error<R::Error>>
    where
        E: RenderElement<R>,
        R: Renderer,
        R::TextureId: Texture,
    {
        let clear_color = clear_color.into();
        let (output_size, output_scale, output_transform) =
            std::convert::TryInto::<(Size<i32, Physical>, Scale<f64>, Transform)>::try_into(&self.mode)?;

        // Output transform is specified in surface-rotation, so inversion gives us the
        // render transform for the output itself.
        let output_transform = output_transform.invert();

        // We have to apply to output transform to the output size so that the intersection
        // tests in damage_output_internal produces the correct results and do not crop
        // damage with the wrong size
        let output_geo = Rectangle::from_size(output_transform.transform_size(output_size));

        // This will hold all the damage we need for this rendering step
        let mut render_elements: Vec<&E> = Vec::with_capacity(elements.len());
        let states = self.damage_output_internal(
            age,
            elements,
            output_scale,
            output_transform,
            output_geo,
            Some(clear_color),
            &mut render_elements,
            None,
        );

        if self.damage.is_empty() {
            trace!("no damage, skipping rendering");
            return Ok(RenderOutputResult::skipped(states));
        }

        self.render_output_internal(renderer, framebuffer, &render_elements, clear_color, states)
    }

    /// Render this output with the provided [`Renderer`] and provided states.
    ///
    /// Note: This is meant for cases, where rendering should happen with a different
    /// age value, but `damage_output` was used previously to reflect some internal
    /// damage tracking.
    ///
    /// - `elements` for this output in front-to-back order
    #[instrument(level = "trace", parent = &self.span, skip(renderer, framebuffer, elements, clear_color, states))]
    #[profiling::function]
    pub fn render_output_with_states<E, R>(
        &mut self,
        renderer: &mut R,
        framebuffer: &mut R::Framebuffer<'_>,
        age: usize,
        elements: &[E],
        clear_color: impl Into<Color32F>,
        states: RenderElementStates,
    ) -> Result<RenderOutputResult<'_>, Error<R::Error>>
    where
        E: RenderElement<R>,
        R: Renderer,
        R::TextureId: Texture,
    {
        let clear_color = clear_color.into();
        let (output_size, output_scale, output_transform) =
            std::convert::TryInto::<(Size<i32, Physical>, Scale<f64>, Transform)>::try_into(&self.mode)?;

        // Output transform is specified in surface-rotation, so inversion gives us the
        // render transform for the output itself.
        let output_transform = output_transform.invert();

        // We have to apply to output transform to the output size so that the intersection
        // tests in damage_output_internal produces the correct results and do not crop
        // damage with the wrong size
        let output_geo = Rectangle::from_size(output_transform.transform_size(output_size));

        // This will hold all the damage we need for this rendering step
        let mut render_elements: Vec<&E> = Vec::with_capacity(elements.len());
        let _ = self.damage_output_internal(
            age,
            elements,
            output_scale,
            output_transform,
            output_geo,
            Some(clear_color),
            &mut render_elements,
            Some(&states),
        );

        if self.damage.is_empty() {
            trace!("no damage, skipping rendering");
            return Ok(RenderOutputResult::skipped(states));
        }

        self.render_output_internal(renderer, framebuffer, &render_elements, clear_color, states)
    }

    /// Damage this output and return the damage without actually rendering the difference
    ///
    /// - `elements` for this output in front-to-back order
    #[instrument(level = "trace", parent = &self.span, skip(elements))]
    #[profiling::function]
    pub fn damage_output<'a, 'e, E>(
        &'a mut self,
        age: usize,
        elements: &'e [E],
    ) -> Result<(Option<&'a Vec<Rectangle<i32, Physical>>>, RenderElementStates), OutputNoMode>
    where
        E: Element,
    {
        let (output_size, output_scale, output_transform) = self.mode.clone().try_into()?;

        // Output transform is specified in surface-rotation, so inversion gives us the
        // render transform for the output itself.
        let output_transform = output_transform.invert();

        // We have to apply to output transform to the output size so that the intersection
        // tests in damage_output_internal produces the correct results and do not crop
        // damage with the wrong size
        let output_geo = Rectangle::from_size(output_transform.transform_size(output_size));

        let mut render_elements: Vec<&E> = Vec::with_capacity(elements.len());
        let states = self.damage_output_internal(
            age,
            elements,
            output_scale,
            output_transform,
            output_geo,
            self.last_state.clear_color,
            &mut render_elements,
            None,
        );

        if self.damage.is_empty() {
            Ok((None, states))
        } else {
            Ok((Some(&self.damage), states))
        }
    }

    /// Fast path for [`Self::damage_output_internal`] when every element stays in the same slot with
    /// the same geometry, source, transform, alpha, and opaque regions (e.g. typing, cursor blink,
    /// clock update, or video playback): avoids O(N^2) opaque subtraction, redundant `damage_since`
    /// and `opaque_regions` queries on unchanged elements, and rebuilding `RenderElementStates`.
    ///
    /// Returns `Some(states)` if the fast path handled the frame, or `None` (leaving `self.last_state`,
    /// `self.opaque_regions`, `self.opaque_regions_index`, `self.render_element_geometry`, and
    /// `render_elements` untouched) to fall back to the full pass.
    #[allow(clippy::too_many_arguments)]
    fn try_damage_fast_path<'a, E>(
        &mut self,
        age: usize,
        elements: &'a [E],
        output_scale: Scale<f64>,
        output_transform: Transform,
        output_geo: Rectangle<i32, Physical>,
        clear_color: Option<Color32F>,
        render_elements: &mut Vec<&'a E>,
        with_states: Option<&RenderElementStates>,
    ) -> Option<RenderElementStates>
    where
        E: Element,
    {
        if !self.last_state.fast_path
            || with_states.is_some()
            || elements.len() != self.last_state.elements.len() + self.last_state.fast_skipped.len()
            || self.last_state.size != Some(output_geo.size)
            || self.last_state.transform != Some(output_transform)
            || self.last_state.clear_color != clear_color
        {
            return None;
        }

        self.damage.clear();
        let mut changed_commits: SmallVec<[(usize, CommitCounter); 4]> = SmallVec::new();
        let mut z_index = 0usize;
        let mut skip_cursor = 0usize;
        let has_skipped = !self.last_state.fast_skipped.is_empty();

        for (input_index, element) in elements.iter().enumerate() {
            if has_skipped
                && let Some((skipped_index, skipped_id, skipped_geo)) =
                    self.last_state.fast_skipped.get(skip_cursor)
                && *skipped_index == input_index
            {
                if element.id() != skipped_id || element.geometry(output_scale) != *skipped_geo {
                    return None;
                }
                skip_cursor += 1;
                continue;
            }

            let (last_id, last_state) = self.last_state.elements.get_index(z_index)?;
            if element.id() != last_id {
                return None;
            }
            let element_geometry = element.geometry(output_scale);
            let instance = &last_state.last_instances[0];
            if !instance.matches(
                element.src(),
                element_geometry,
                element.transform(),
                element.alpha(),
                z_index,
                element.is_framebuffer_effect(),
            ) {
                return None;
            }

            let current_commit = element.current_commit();
            if current_commit != last_state.last_commit {
                let expected = &self.opaque_regions[self.opaque_regions_index[z_index].clone()];
                let mut actual = element
                    .opaque_regions(output_scale)
                    .into_iter()
                    .map(|mut region| {
                        region.loc += element_geometry.loc;
                        region
                    })
                    .filter_map(|geo| geo.intersection(output_geo));
                for &exp in expected {
                    if actual.next() != Some(exp) {
                        return None;
                    }
                }
                if actual.next().is_some() {
                    return None;
                }

                let element_loc = element_geometry.loc;
                self.damage.extend(
                    element
                        .damage_since(output_scale, Some(last_state.last_commit))
                        .into_iter()
                        .map(|mut d| {
                            d.loc += element_loc;
                            d
                        })
                        .filter_map(|geo| geo.intersection(output_geo)),
                );
                changed_commits.push((z_index, current_commit));
            } else if cfg!(debug_assertions) {
                let expected = &self.opaque_regions[self.opaque_regions_index[z_index].clone()];
                let actual: Vec<_> = element
                    .opaque_regions(output_scale)
                    .into_iter()
                    .map(|mut region| {
                        region.loc += element_geometry.loc;
                        region
                    })
                    .filter_map(|geo| geo.intersection(output_geo))
                    .collect();
                debug_assert_eq!(expected, actual.as_slice());
            }

            z_index += 1;
        }

        if has_skipped {
            let mut skip_cursor = 0usize;
            for (input_index, element) in elements.iter().enumerate() {
                if self
                    .last_state
                    .fast_skipped
                    .get(skip_cursor)
                    .is_some_and(|(idx, _, _)| *idx == input_index)
                {
                    skip_cursor += 1;
                } else {
                    render_elements.push(element);
                }
            }
        } else {
            render_elements.extend(elements.iter());
        }

        if self.skip_unchanged && age > 1 && !self.damage.iter().any(|rect| rect.overlaps(output_geo)) {
            trace!("nothing new damaged, leaving the older framebuffer alone");
            self.damage.clear();
            return Some(self.last_state.element_render_states.clone());
        }

        let mut new_damage = self.damage.clone();
        new_damage.shrink_to_fit();

        if age > 0 && self.last_state.old_damage.len() >= age {
            trace!("age of {} recent enough, using old damage", age);
            self.last_state.old_damage.truncate(age);
            self.damage
                .extend(self.last_state.old_damage.iter().take(age - 1).flatten().copied());
        } else {
            trace!(
                "no old damage available, re-render everything. age: {} old_damage len: {}",
                age,
                self.last_state.old_damage.len(),
            );
            self.last_state.old_damage.truncate(MAX_AGE);
            self.damage.clear();
            self.damage.push(output_geo);
        }

        self.damage.retain_mut(|rect| {
            if let Some(intersected) = rect.intersection(output_geo) {
                *rect = intersected;
                true
            } else {
                false
            }
        });

        self.damage_shaper.shape_damage(&mut self.damage);

        if self.damage.is_empty() {
            trace!("nothing damaged, exiting early");
            return Some(self.last_state.element_render_states.clone());
        }

        for (z_index, commit) in changed_commits {
            self.last_state.elements[z_index].last_commit = commit;
        }
        self.last_state.old_damage.push_front(new_damage);

        Some(self.last_state.element_render_states.clone())
    }

    #[allow(clippy::too_many_arguments)]
    #[profiling::function]
    fn damage_output_internal<'a, E>(
        &mut self,
        age: usize,
        elements: &'a [E],
        output_scale: Scale<f64>,
        output_transform: Transform,
        output_geo: Rectangle<i32, Physical>,
        clear_color: Option<Color32F>,
        render_elements: &mut Vec<&'a E>,
        with_states: Option<&RenderElementStates>,
    ) -> RenderElementStates
    where
        E: Element,
    {
        if let Some(states) = self.try_damage_fast_path(
            age,
            elements,
            output_scale,
            output_transform,
            output_geo,
            clear_color,
            render_elements,
            with_states,
        ) {
            return states;
        }

        self.damage.clear();
        self.opaque_regions.clear();
        self.opaque_regions_index.clear();
        self.element_damage_index.clear();

        let mut element_render_states = RenderElementStates {
            states: HashMap::with_capacity_and_hasher(elements.len(), Default::default()),
        };

        // we have to take the element damage to be able to move it around
        let mut element_damage = std::mem::take(&mut self.element_damage);

        let mut element_visible_area_workhouse = std::mem::take(&mut self.element_visible_area_workhouse);
        let mut render_element_geometry = std::mem::take(&mut self.render_element_geometry);
        render_element_geometry.clear();
        let mut render_element_z_index = 0;
        // The same elements as last time, in the same order and places, each once: then their states are kept and
        // only their commits move on, and none is gone.
        let mut elements_unchanged = true;
        let mut all_unique = true;
        let mut has_framebuffer_effect = false;
        let mut fast_skipped: Vec<(usize, Id, Rectangle<i32, Physical>)> = Vec::new();
        for (input_index, element) in elements.iter().enumerate() {
            let element_id = element.id();
            let element_geometry = element.geometry(output_scale);
            let element_loc = element_geometry.loc;

            // First test if the element overlaps with the output
            // if not we can skip it
            let element_output_geometry = match element_geometry.intersection(output_geo) {
                Some(geo) => geo,
                None => {
                    fast_skipped.push((input_index, element_id.clone(), element_geometry));
                    continue;
                }
            };

            // Then test if the element is completely hidden behind opaque regions
            let element_visible_area = if self.opaque_regions.is_empty() {
                (element_output_geometry.size.w * element_output_geometry.size.h) as usize
            } else {
                element_visible_area_workhouse.clear();
                element_visible_area_workhouse.push(element_output_geometry);
                element_visible_area_workhouse = Rectangle::subtract_rects_many_in_place(
                    element_visible_area_workhouse,
                    self.opaque_regions.iter().copied(),
                );
                element_visible_area_workhouse
                    .iter()
                    .fold(0usize, |acc, item| acc + (item.size.w * item.size.h) as usize)
            };

            // No need to draw a completely hidden element
            if element_visible_area == 0 {
                // We allow multiple instance of a single element, so do not
                // override the state if we already have one
                if !element_render_states.states.contains_key(element_id) {
                    element_render_states
                        .states
                        .insert(element_id.clone(), RenderElementState::skipped());
                    fast_skipped.push((input_index, element_id.clone(), element_geometry));
                } else {
                    all_unique = false;
                }
                continue;
            }

            let element_src = element.src();
            let element_transform = element.transform();
            let element_alpha = element.alpha();
            // Mostly where it was in the list last time.
            let indexed_state = self
                .last_state
                .elements
                .get_index(render_element_z_index)
                .filter(|(id, _)| *id == element_id)
                .map(|(_, state)| state);
            let element_last_state = indexed_state.or_else(|| self.last_state.elements.get(element_id));
            let element_is_framebuffer_effect = element.is_framebuffer_effect();
            has_framebuffer_effect |= element_is_framebuffer_effect;

            self.element_damage_index.push(self.damage.len());
            if element_last_state
                .map(|s| {
                    !s.instance_matches(
                        element_src,
                        element_geometry,
                        element_transform,
                        element_alpha,
                        render_element_z_index,
                        element_is_framebuffer_effect,
                    )
                })
                .unwrap_or(true)
            {
                elements_unchanged = false;
                if let Some(intersection) = element_geometry.intersection(output_geo) {
                    self.damage.push(intersection);
                }
                if let Some(state) = element_last_state {
                    self.damage.extend(
                        state
                            .last_instances
                            .iter()
                            .filter_map(|i| i.last_geometry.intersection(output_geo)),
                    );
                }
            } else {
                if !indexed_state.is_some_and(|s| s.last_instances.len() == 1) {
                    elements_unchanged = false;
                }
                let element_output_damage = element
                    .damage_since(output_scale, element_last_state.map(|s| s.last_commit))
                    .into_iter()
                    .map(|mut d| {
                        d.loc += element_loc;
                        d
                    })
                    .filter_map(|geo| geo.intersection(output_geo));
                self.damage.extend(element_output_damage);
            }

            let element_opaque_regions_start_index = self.opaque_regions.len();
            let element_opaque_regions = element
                .opaque_regions(output_scale)
                .into_iter()
                .map(|mut region| {
                    region.loc += element_loc;
                    region
                })
                .filter_map(|geo| geo.intersection(output_geo));
            self.opaque_regions.extend(element_opaque_regions);
            let element_opaque_regions_end_index = self.opaque_regions.len();
            self.opaque_regions_index
                .push(element_opaque_regions_start_index..element_opaque_regions_end_index);

            render_element_z_index += 1;
            render_elements.push(element);
            render_element_geometry.push(element_geometry);

            // One look-up: an element is mostly there once.
            match element_render_states.states.entry(element_id.clone()) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    all_unique = false;
                    let state = entry.get_mut();
                    if matches!(state.presentation_state, RenderElementPresentationState::Skipped) {
                        *state = RenderElementState::rendered(element_visible_area);
                    } else {
                        state.visible_area += element_visible_area;
                    }
                    if element_is_framebuffer_effect {
                        // if we have multiple instance of the same Id, we need to force a call
                        // to `capture_framebuffer` before both `draw`-calls, as we can't rely on the cache.
                        static WARN_ONCE: Once = Once::new();
                        WARN_ONCE.call_once(|| {
                            warn!("Duplicated FramebufferEffect element. Re-capturing every frame");
                        });
                        state.needs_capture = true;
                    }
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(RenderElementState::rendered(element_visible_area));
                }
            }
        }
        std::mem::swap(
            &mut self.element_visible_area_workhouse,
            &mut element_visible_area_workhouse,
        );

        let mut force_effect_redraw = false;
        elements_unchanged &= render_elements.len() == self.last_state.elements.len();

        // add the damage for elements gone that are not covered an opaque region
        if !elements_unchanged {
            let mut elements_gone = self
                .last_state
                .elements
                .iter()
                .filter(|(id, _)| {
                    element_render_states
                        .states
                        .get(id)
                        .map(|state| state.presentation_state == RenderElementPresentationState::Skipped)
                        .unwrap_or(true)
                })
                .peekable();

            if elements_gone.peek().is_some() {
                force_effect_redraw = true;
            }

            for (_, state) in elements_gone {
                self.damage.extend(
                    state
                        .last_instances
                        .iter()
                        .filter_map(|i| i.last_geometry.intersection(output_geo)),
                );
            }
        }

        // damage regions no longer covered by opaque regions
        if self.last_state.opaque_regions != self.opaque_regions {
            element_damage.clear();
            element_damage.extend_from_slice(&self.last_state.opaque_regions);
            element_damage =
                Rectangle::subtract_rects_many_in_place(element_damage, self.opaque_regions.iter().copied());
            if element_damage.iter().any(|rect| !rect.is_empty()) {
                force_effect_redraw = true;
            }
            self.damage.extend_from_slice(&element_damage);
        }

        // we no longer need the element damage, return it so that we can
        // re-use its allocation next time
        std::mem::swap(&mut self.element_damage, &mut element_damage);

        if self.last_state.size != Some(output_geo.size)
            || self.last_state.transform != Some(output_transform)
            || self.last_state.clear_color != clear_color
        {
            // The output geometry or transform changed, so just damage everything
            trace!(
                previous_geometry = ?self.last_state.size,
                current_geometry = ?output_geo.size,
                previous_transform = ?self.last_state.transform,
                current_transform = ?output_transform,
                previous_clear_color = ?self.last_state.clear_color,
                current_clear_color = ?clear_color,
                "Output geometry, transform or clear color changed, damaging whole output geometry");
            self.damage.clear();
            self.damage.push(output_geo);
            force_effect_redraw = true;
        }

        // for backdrop elements check if anything below them changed and add full-damage, if it did.
        for (z_index, element) in render_elements
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, e)| e.is_framebuffer_effect())
        {
            let damage_index = if force_effect_redraw {
                0
            } else {
                self.element_damage_index[z_index]
            };
            let opaque_regions_index = if force_effect_redraw {
                self.opaque_regions.len()
            } else {
                self.opaque_regions_index[z_index].start
            };
            let element_geometry = render_element_geometry[z_index];
            // SAFETY: render_elements only contains elements overlapping with the output geometry
            let intersection = element_geometry.intersection(output_geo).unwrap();
            let element_state = element_render_states.states.get_mut(element.id()).unwrap();
            let with_element_state = with_states
                .as_ref()
                .and_then(|states| states.states.get(element.id()));

            if element_state.needs_capture
                || with_element_state.is_some_and(|state| state.needs_capture)
                || self
                    .damage
                    .iter()
                    .skip(damage_index)
                    .any(|d| d.overlaps(intersection))
            {
                element_state.needs_capture = true;
                self.damage.push(intersection);
                // also drop all opaque regions on top, so they don't block re-drawing below the blur element
                for region in self.opaque_regions.iter_mut().take(opaque_regions_index) {
                    // we want to leave `self.opaque_regions_index` intact,
                    // fixing it up would be very involved, so lets do the next best thing
                    // and keep at least part of the opaque region, if possible.
                    *region = Rectangle::subtract_rect(*region, intersection)
                        .into_iter()
                        .next()
                        .unwrap_or_default();
                }
            }
        }

        // Nothing new: an older framebuffer stays as it is if it is only shown when something changed.
        if self.skip_unchanged && age > 1 && !self.damage.iter().any(|rect| rect.overlaps(output_geo)) {
            trace!("nothing new damaged, leaving the older framebuffer alone");
            self.damage.clear();
            self.render_element_geometry = render_element_geometry;
            self.last_state.fast_path = false;
            return element_render_states;
        }

        // That is all completely new damage, which we need to store for subsequent renders
        let mut new_damage = self.damage.clone();
        new_damage.shrink_to_fit();

        // We now add old damage states, if we have an age value
        if age > 0 && self.last_state.old_damage.len() >= age {
            trace!("age of {} recent enough, using old damage", age);
            // We do not need even older states anymore
            self.last_state.old_damage.truncate(age);
            self.damage
                .extend(self.last_state.old_damage.iter().take(age - 1).flatten().copied());
        } else {
            trace!(
                "no old damage available, re-render everything. age: {} old_damage len: {}",
                age,
                self.last_state.old_damage.len(),
            );
            // we still truncate the old damage to prevent growing
            // indefinitely in case we are continuously called with
            // an age of 0
            self.last_state.old_damage.truncate(MAX_AGE);
            // just damage everything, if we have no damage
            self.damage.clear();
            self.damage.push(output_geo);
        };

        // Optimize the damage for rendering

        // Clamp all rectangles to the bounds removing the ones without intersection.
        self.damage.retain_mut(|rect| {
            if let Some(intersected) = rect.intersection(output_geo) {
                *rect = intersected;
                true
            } else {
                false
            }
        });

        self.damage_shaper.shape_damage(&mut self.damage);

        if self.damage.is_empty() {
            trace!("nothing damaged, exiting early");
            self.render_element_geometry = render_element_geometry;
            self.last_state.fast_path = false;
            return element_render_states;
        }

        if elements_unchanged {
            // The same elements in the same places: only their commits move on.
            for (z_index, elem) in render_elements.iter().enumerate() {
                self.last_state.elements[z_index].last_commit = elem.current_commit();
            }
        } else {
            let mut new_elements_state = std::mem::take(&mut self.last_state.elements);
            new_elements_state.clear();
            new_elements_state.reserve(render_elements.len());
            let new_elements_state =
                render_elements
                    .iter()
                    .enumerate()
                    .fold(new_elements_state, |mut map, (z_index, elem)| {
                        let id = elem.id();
                        let elem_src = elem.src();
                        let elem_alpha = elem.alpha();
                        let elem_geometry = render_element_geometry[z_index];
                        let elem_transform = elem.transform();
                        let element_is_framebuffer_effect = elem.is_framebuffer_effect();

                        if let Some(state) = map.get_mut(id) {
                            state.last_instances.push(ElementInstanceState {
                                last_src: elem_src,
                                last_geometry: elem_geometry,
                                last_transform: elem_transform,
                                last_alpha: elem_alpha,
                                last_z_index: z_index,
                                last_is_framebuffer_effect: element_is_framebuffer_effect,
                            });
                        } else {
                            let current_commit = elem.current_commit();
                            map.insert(
                                id.clone(),
                                ElementState {
                                    last_commit: current_commit,
                                    last_instances: smallvec![ElementInstanceState {
                                        last_src: elem_src,
                                        last_geometry: elem_geometry,
                                        last_transform: elem_transform,
                                        last_alpha: elem_alpha,
                                        last_z_index: z_index,
                                        last_is_framebuffer_effect: element_is_framebuffer_effect,
                                    }],
                                },
                            );
                        }

                        map
                    });

            self.last_state
                .effects_cache
                .retain(|id, _| new_elements_state.contains_key(id));
            self.last_state.elements = new_elements_state;
        }
        self.last_state.size = Some(output_geo.size);
        self.last_state.transform = Some(output_transform);
        self.last_state.old_damage.push_front(new_damage);
        self.last_state.opaque_regions.clear();
        self.last_state
            .opaque_regions
            .extend(self.opaque_regions.iter().copied());
        self.last_state.opaque_regions.shrink_to_fit();
        self.last_state.clear_color = clear_color;
        self.render_element_geometry = render_element_geometry;
        let can_fast_path = all_unique && !has_framebuffer_effect && self.last_state.elements.len() == render_elements.len();
        self.last_state.fast_path = can_fast_path;
        if can_fast_path {
            self.last_state.fast_skipped = fast_skipped;
            self.last_state.element_render_states = element_render_states.clone();
        } else {
            self.last_state.fast_skipped.clear();
            self.last_state.element_render_states.states.clear();
        }

        element_render_states
    }

    #[instrument(level = "trace", parent = &self.span, skip(renderer, framebuffer, render_elements, clear_color, states))]
    #[profiling::function]
    fn render_output_internal<E, R>(
        &mut self,
        renderer: &mut R,
        framebuffer: &mut R::Framebuffer<'_>,
        render_elements: &[E],
        clear_color: Color32F,
        states: RenderElementStates,
    ) -> Result<RenderOutputResult<'_>, Error<R::Error>>
    where
        E: RenderElement<R>,
        R: Renderer,
        R::TextureId: Texture,
    {
        let (output_size, output_scale, output_transform) =
            std::convert::TryInto::<(Size<i32, Physical>, Scale<f64>, Transform)>::try_into(&self.mode)?;
        // Output transform is specified in surface-rotation, so inversion gives us the
        // render transform for the output itself.
        let output_transform = output_transform.invert();

        trace!(
            "rendering with damage {:?} and opaque regions {:?}",
            self.damage, self.opaque_regions
        );

        let render_res = (|| {
            // we have to take the element damage to be able to move it around
            let mut element_damage = std::mem::take(&mut self.element_damage);
            let mut element_opaque_regions = std::mem::take(&mut self.element_opaque_regions);
            let mut frame = renderer.render(framebuffer, output_size, output_transform)?;

            element_damage.clear();
            element_damage.extend_from_slice(&self.damage);
            element_damage =
                Rectangle::subtract_rects_many_in_place(element_damage, self.opaque_regions.iter().copied());

            trace!("clearing damage {:?}", element_damage);
            frame.clear(clear_color, &element_damage)?;

            for (z_index, element) in render_elements.iter().enumerate().rev() {
                let element_id = element.id();
                // As `damage_output_internal` found it.
                let element_geometry = self.render_element_geometry[z_index];
                debug_assert_eq!(element_geometry, element.geometry(output_scale));

                element_damage.clear();
                if let [single] = self.damage.as_slice() {
                    let Some(hit) = single.intersection(element_geometry) else {
                        trace!(
                            "skipping rendering element {:?} with geometry {:?}, no damage",
                            element_id, element_geometry
                        );
                        continue;
                    };
                    element_damage.push(hit);
                } else {
                    element_damage.extend(
                        self.damage
                            .iter()
                            .filter_map(|d| d.intersection(element_geometry)),
                    );
                    if element_damage.is_empty() {
                        trace!(
                            "skipping rendering element {:?} with geometry {:?}, no damage",
                            element_id, element_geometry
                        );
                        continue;
                    }
                }

                let element_opaque_regions_range = &self.opaque_regions_index[z_index];
                element_damage = Rectangle::subtract_rects_many_in_place(
                    element_damage,
                    self.opaque_regions[..element_opaque_regions_range.start]
                        .iter()
                        .copied(),
                );
                if element_damage.is_empty() {
                    trace!(
                        "skipping rendering element {:?} with geometry {:?}, no damage",
                        element_id, element_geometry
                    );
                    continue;
                }
                element_damage.iter_mut().for_each(|d| {
                    d.loc -= element_geometry.loc;
                });

                element_opaque_regions.clear();
                element_opaque_regions.extend(
                    self.opaque_regions[element_opaque_regions_range.start..element_opaque_regions_range.end]
                        .iter()
                        .copied()
                        .map(|mut rect| {
                            rect.loc -= element_geometry.loc;
                            rect
                        }),
                );

                trace!(
                    "rendering element {:?} with geometry {:?} and damage {:?}",
                    element_id, element_geometry, element_damage,
                );

                let element_src = element.src();
                if element.is_framebuffer_effect()
                    && states
                        .element_render_state(element_id.clone())
                        .is_some_and(|state| state.needs_capture)
                {
                    let cache = self
                        .last_state
                        .effects_cache
                        .entry(element_id.clone())
                        .or_default();
                    element.capture_framebuffer(&mut frame, element_src, element_geometry, cache)?;
                }

                element.draw(
                    &mut frame,
                    element_src,
                    element_geometry,
                    &element_damage,
                    &element_opaque_regions,
                    self.last_state.effects_cache.get(element_id),
                )?;
            }

            // return the element damage so that we can re-use the allocation
            std::mem::swap(&mut self.element_damage, &mut element_damage);
            std::mem::swap(&mut self.element_opaque_regions, &mut element_opaque_regions);
            frame.finish()
        })();

        match render_res {
            Ok(sync) => Ok(RenderOutputResult {
                sync,
                damage: Some(&self.damage),
                states,
            }),
            Err(err) => {
                // if the rendering errors on us, we need to be prepared, that this whole buffer was partially updated and thus now unusable.
                // thus clean our old states before returning
                self.last_state = Default::default();
                Err(Error::Rendering(err))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::renderer::{
        element::{
            Kind,
            solid::{SolidColorBuffer, SolidColorRenderElement},
        },
        test::{DummyError, DummyFrame, DummyFramebuffer, DummyRenderer},
        utils::OpaqueRegions,
    };
    use crate::utils::{Logical, Point};

    fn render(tracker: &mut OutputDamageTracker, age: usize, element: &SolidColorRenderElement) -> bool {
        let mut renderer = DummyRenderer;
        let mut framebuffer = DummyFramebuffer;
        let result = tracker
            .render_output(
                &mut renderer,
                &mut framebuffer,
                age,
                std::slice::from_ref(element),
                [0.0; 4],
            )
            .expect("dummy rendering does not fail");
        result.damage.is_some()
    }

    #[test]
    fn an_older_framebuffer_is_left_alone_when_nothing_changed() {
        let element = |buffer: &SolidColorBuffer| {
            SolidColorRenderElement::from_buffer(buffer, Point::from((10, 10)), 1.0, 1.0, Kind::Unspecified)
        };
        for skip in [false, true] {
            let mut buffer = SolidColorBuffer::new((100, 100), [1.0, 0.0, 0.0, 1.0]);
            let mut tracker = OutputDamageTracker::new((640, 480), 1.0, Transform::Normal);
            tracker.set_skip_unchanged(skip);
            assert!(render(&mut tracker, 0, &element(&buffer)), "the first frame");
            buffer.update((100, 100), [0.0, 1.0, 0.0, 1.0]);
            assert!(render(&mut tracker, 2, &element(&buffer)), "a change");
            assert!(
                !render(&mut tracker, 1, &element(&buffer)),
                "the newest framebuffer, nothing new"
            );
            assert_eq!(
                render(&mut tracker, 2, &element(&buffer)),
                !skip,
                "an older one, nothing new"
            );
            assert!(
                render(&mut tracker, 0, &element(&buffer)),
                "unknown contents are always drawn"
            );
        }
    }

    fn damage(
        tracker: &mut OutputDamageTracker,
        age: usize,
        elements: &[SolidColorRenderElement],
    ) -> Vec<Rectangle<i32, Physical>> {
        let mut renderer = DummyRenderer;
        let mut framebuffer = DummyFramebuffer;
        let result = tracker
            .render_output(&mut renderer, &mut framebuffer, age, elements, [0.0; 4])
            .expect("dummy rendering does not fail");
        result.damage.cloned().unwrap_or_default()
    }

    fn at(buffer: &SolidColorBuffer, x: i32, y: i32) -> SolidColorRenderElement {
        SolidColorRenderElement::from_buffer(buffer, Point::from((x, y)), 1.0, 1.0, Kind::Unspecified)
    }

    fn rect(x: i32, y: i32, w: i32, h: i32) -> Rectangle<i32, Physical> {
        Rectangle::new((x, y).into(), (w, h).into())
    }

    #[test]
    fn the_same_elements_in_the_same_places_damage_only_what_they_changed() {
        let mut a = SolidColorBuffer::new((100, 100), [1.0, 0.0, 0.0, 1.0]);
        let b = SolidColorBuffer::new((100, 100), [0.0, 0.0, 1.0, 1.0]);
        let mut tracker = OutputDamageTracker::new((640, 480), 1.0, Transform::Normal);
        assert!(!damage(&mut tracker, 0, &[at(&a, 10, 10), at(&b, 200, 10)]).is_empty());
        a.update((100, 100), [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(
            damage(&mut tracker, 1, &[at(&a, 10, 10), at(&b, 200, 10)]),
            [rect(10, 10, 100, 100)]
        );
        assert_eq!(damage(&mut tracker, 1, &[at(&a, 10, 10), at(&b, 200, 10)]), []);
        a.update((100, 100), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(
            damage(&mut tracker, 1, &[at(&a, 10, 10), at(&b, 200, 10)]),
            [rect(10, 10, 100, 100)]
        );
        // One gone: where it was.
        assert_eq!(
            damage(&mut tracker, 1, &[at(&a, 10, 10)]),
            [rect(200, 10, 100, 100)]
        );
        // Back: where it is.
        assert_eq!(
            damage(&mut tracker, 1, &[at(&a, 10, 10), at(&b, 200, 10)]),
            [rect(200, 10, 100, 100)]
        );
    }

    #[test]
    fn elements_that_change_places_are_damaged() {
        let a = SolidColorBuffer::new((100, 100), [1.0, 0.0, 0.0, 1.0]);
        let b = SolidColorBuffer::new((100, 100), [0.0, 0.0, 1.0, 1.0]);
        let mut tracker = OutputDamageTracker::new((640, 480), 1.0, Transform::Normal);
        damage(&mut tracker, 0, &[at(&a, 10, 10), at(&b, 50, 50)]);
        // The other one in front: both, all of them.
        let swapped = damage(&mut tracker, 1, &[at(&b, 50, 50), at(&a, 10, 10)]);
        let bounds = swapped.iter().fold(swapped[0], |bounds, r| bounds.merge(*r));
        assert_eq!(bounds, rect(10, 10, 140, 140));
        for element in [rect(10, 10, 100, 100), rect(50, 50, 100, 100)] {
            assert!(Rectangle::subtract_rects_many([element], swapped.iter().copied()).is_empty());
        }
        assert_eq!(damage(&mut tracker, 1, &[at(&b, 50, 50), at(&a, 10, 10)]), []);
        // Moved: where it was and where it is.
        assert_eq!(
            damage(&mut tracker, 1, &[at(&b, 60, 50), at(&a, 10, 10)]),
            [rect(50, 50, 110, 100)]
        );
        assert_eq!(damage(&mut tracker, 1, &[at(&b, 60, 50), at(&a, 10, 10)]), []);
    }

    #[test]
    fn an_element_shown_twice_is_followed_in_both_places() {
        let a = SolidColorBuffer::new((100, 100), [1.0, 0.0, 0.0, 1.0]);
        let mut tracker = OutputDamageTracker::new((640, 480), 1.0, Transform::Normal);
        damage(&mut tracker, 0, &[at(&a, 10, 10), at(&a, 300, 10)]);
        assert_eq!(damage(&mut tracker, 1, &[at(&a, 10, 10), at(&a, 300, 10)]), []);
        assert_eq!(
            damage(&mut tracker, 1, &[at(&a, 10, 10)]),
            [rect(300, 10, 100, 100)]
        );
        // A second instance where there was none: both of them, as before.
        let both = [rect(10, 10, 100, 100), rect(300, 10, 100, 100)];
        assert_eq!(damage(&mut tracker, 1, &[at(&a, 10, 10), at(&a, 300, 10)]), both);
        assert_eq!(damage(&mut tracker, 1, &[at(&a, 300, 10)]), both);
        assert_eq!(damage(&mut tracker, 1, &[at(&a, 300, 10)]), []);
    }

    /// An element with an opaque region of its own, apart from its alpha, as a surface has with its buffer.
    struct Tile {
        id: Id,
        geometry: Rectangle<i32, Physical>,
        commit: CommitCounter,
        opaque: bool,
        alpha: f32,
    }

    impl Element for Tile {
        fn id(&self) -> &Id {
            &self.id
        }

        fn current_commit(&self) -> CommitCounter {
            self.commit
        }

        fn src(&self) -> Rectangle<f64, BufferCoords> {
            Rectangle::from_size((f64::from(self.geometry.size.w), f64::from(self.geometry.size.h)).into())
        }

        fn geometry(&self, _scale: Scale<f64>) -> Rectangle<i32, Physical> {
            self.geometry
        }

        fn opaque_regions(&self, _scale: Scale<f64>) -> OpaqueRegions<i32, Physical> {
            if self.opaque {
                OpaqueRegions::from_slice(&[Rectangle::from_size(self.geometry.size)])
            } else {
                OpaqueRegions::default()
            }
        }

        fn alpha(&self) -> f32 {
            self.alpha
        }
    }

    impl RenderElement<DummyRenderer> for Tile {
        fn draw(
            &self,
            _frame: &mut DummyFrame,
            _src: Rectangle<f64, BufferCoords>,
            _dst: Rectangle<i32, Physical>,
            _damage: &[Rectangle<i32, Physical>],
            _opaque_regions: &[Rectangle<i32, Physical>],
            _cache: Option<&UserDataMap>,
        ) -> Result<(), DummyError> {
            Ok(())
        }
    }

    /// The fast path of `damage_output_internal` (the same elements in the same places as in the frame before) gives
    /// the damage and element states the full pass gives, frame by frame, through random changes of the elements and
    /// of the output.
    #[test]
    fn the_fast_path_gives_what_the_full_pass_gives() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        /// What a client shows: its contents, their size and whether they are opaque.
        struct Contents {
            id: Id,
            size: (i32, i32),
            commit: CommitCounter,
            opaque: bool,
        }
        /// Where they are shown, and how translucent.
        struct Piece {
            contents: usize,
            at: (i32, i32),
            alpha: f32,
        }
        let mut renderer = DummyRenderer;
        let mut framebuffer = DummyFramebuffer;
        for skip_unchanged in [false, true] {
            let mut fast = OutputDamageTracker::new((640, 480), 1.0, Transform::Normal);
            let mut full = OutputDamageTracker::new((640, 480), 1.0, Transform::Normal);
            fast.set_skip_unchanged(skip_unchanged);
            full.set_skip_unchanged(skip_unchanged);
            let mut contents: Vec<Contents> = (0..8)
                .map(|i| Contents {
                    id: Id::new(),
                    size: if i == 0 { (200, 200) } else { (60 + 20 * i, 120) },
                    commit: CommitCounter::default(),
                    opaque: i % 3 == 0,
                })
                .collect();
            // Front to back: one behind the first, one off the output, some partly off it.
            let mut pieces: Vec<Piece> = (0..8)
                .map(|i| Piece {
                    contents: i,
                    at: match i {
                        0 => (50, 50),
                        1 => (80, 80),
                        2 => (700, 50),
                        _ => ((i as i32 * 70) % 500 - 30, (i as i32 * 50) % 340),
                    },
                    alpha: 1.0,
                })
                .collect();
            let mut clear = [0.0f32, 0.0, 0.0, 1.0];
            let mut eligible = 0;
            let steps = 3000;
            for step in 0..steps {
                match next(20) {
                    // Mostly a new picture of one of them (typing, a video), as opaque as before.
                    0..=7 => contents[next(8)].commit.increment(),
                    // No longer opaque, or opaque now: often the one in front, which may hide others.
                    8..=10 => {
                        let front = pieces.first().map(|p| p.contents).filter(|_| next(2) == 0);
                        let changed = &mut contents[front.unwrap_or_else(|| next(8))];
                        changed.opaque = !changed.opaque;
                        changed.commit.increment();
                    }
                    11 => {}
                    12 if !pieces.is_empty() => {
                        let piece = next(pieces.len());
                        pieces[piece].at = (next(760) as i32 - 60, next(560) as i32 - 40);
                    }
                    // Behind the one in front.
                    13 if pieces.len() > 1 => {
                        let piece = 1 + next(pieces.len() - 1);
                        pieces[piece].at = (pieces[0].at.0 + next(40) as i32, pieces[0].at.1 + next(40) as i32);
                    }
                    14 if pieces.len() > 1 => {
                        let (a, b) = (next(pieces.len()), next(pieces.len()));
                        pieces.swap(a, b);
                    }
                    // Gone, or one more: of contents that may be shown already (two instances of one id).
                    15 => {
                        if pieces.len() > 2 && next(2) == 0 {
                            pieces.remove(next(pieces.len()));
                        } else {
                            let at = (next(700) as i32 - 30, next(500) as i32 - 20);
                            pieces.insert(next(pieces.len() + 1), Piece { contents: next(8), at, alpha: 1.0 });
                        }
                    }
                    16 if !pieces.is_empty() => {
                        let piece = next(pieces.len());
                        pieces[piece].alpha = if pieces[piece].alpha < 1.0 { 1.0 } else { 0.6 };
                    }
                    17 => {
                        let changed = &mut contents[next(8)];
                        changed.size = (40 + next(200) as i32, 40 + next(200) as i32);
                        changed.commit.increment();
                    }
                    18 => clear[next(3)] = next(10) as f32 / 10.0,
                    _ => {
                        let size = [(640, 480), (800, 600)][next(2)];
                        let scale = [1.0, 2.0, 1.5][next(3)];
                        let transform = [Transform::Normal, Transform::_90, Transform::_180, Transform::Flipped270][next(4)];
                        for tracker in [&mut fast, &mut full] {
                            tracker.mode = OutputModeSource::Static {
                                size: size.into(),
                                scale: Scale::from(scale),
                                transform,
                            };
                        }
                    }
                }
                let OutputModeSource::Static { scale, .. } = fast.mode else {
                    unreachable!()
                };
                let elements: Vec<Tile> = pieces
                    .iter()
                    .map(|piece| {
                        let shown = &contents[piece.contents];
                        let size = Size::<i32, Logical>::from(shown.size).to_physical_precise_round(scale);
                        Tile {
                            id: shown.id.clone(),
                            geometry: Rectangle::new(piece.at.into(), size),
                            commit: shown.commit,
                            opaque: shown.opaque,
                            alpha: piece.alpha,
                        }
                    })
                    .collect();
                let age = if step == 0 { 0 } else { next(4) };
                eligible += usize::from(fast.last_state.fast_path);
                full.last_state.fast_path = false;
                let fast_frame = fast
                    .render_output(&mut renderer, &mut framebuffer, age, &elements, clear)
                    .unwrap();
                let full_frame = full
                    .render_output(&mut renderer, &mut framebuffer, age, &elements, clear)
                    .unwrap();
                let what = format!("step {step}, skip_unchanged {skip_unchanged}, age {age}");
                assert_eq!(fast_frame.damage, full_frame.damage, "{what}");
                let states = |frame: &RenderOutputResult<'_>| {
                    let mut states: Vec<_> = frame
                        .states
                        .states
                        .iter()
                        .map(|(id, s)| (format!("{id:?}"), s.visible_area, s.presentation_state, s.needs_capture))
                        .collect();
                    states.sort_by(|a, b| a.0.cmp(&b.0));
                    states
                };
                assert_eq!(states(&fast_frame), states(&full_frame), "{what}");
            }
            // Else this compared the full pass with itself.
            assert!(eligible > steps / 5, "the fast path was tried in {eligible} of {steps} frames");
        }
    }
}
