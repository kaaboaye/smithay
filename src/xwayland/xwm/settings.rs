//! Types related to XSETTINGS handling
//!
//! See <https://specifications.freedesktop.org/xsettings-spec/0.5/>

use std::{borrow::Borrow, collections::HashMap, hash::Hash, sync::Arc};

use tracing::{debug, warn};
use x11rb::{
    connection::Connection,
    errors::{ConnectionError, ReplyError, ReplyOrIdError},
    protocol::xproto::{
        ClientMessageEvent, ConnectionExt as _, EventMask, PropMode, Screen, Window, WindowClass,
    },
    rust_connection::RustConnection,
    wrapper::ConnectionExt as _,
};

use crate::xwayland::xwm::OwnedX11Window;

/// The XSETTINGS of the window manager, published only while it is the screen's XSETTINGS manager.
///
/// It becomes one only when the compositor sets settings and no other client (such as `xsettingsd` or
/// `gnome-settings-daemon`) is one, and it stops being one when another takes the selection, as the specification
/// asks of a manager: an X11 window manager like i3 is no XSETTINGS manager at all, and a manager that started before
/// the compositor (or before it restarted) keeps its selection.
#[derive(Debug)]
pub(super) struct XSettings {
    /// The window that owns `_XSETTINGS_S0` and carries the settings, while this window manager is the manager.
    window: Option<OwnedX11Window>,
    atoms: super::Atoms,
    values: HashMap<String, Setting>,
    current_serial: u32,
}

#[derive(Debug)]
struct Setting {
    val: Value,
    last_changed_serial: u32,
}

#[derive(Debug)]
/// XSETTINGS value
pub enum Value {
    /// String value
    String(String),
    /// Integer value
    Integer(i32),
    /// Color value
    Color([u16; 4]),
}

impl From<String> for Value {
    fn from(value: String) -> Self {
        Value::String(value)
    }
}
impl From<i32> for Value {
    fn from(value: i32) -> Self {
        Value::Integer(value)
    }
}
impl From<[u16; 4]> for Value {
    fn from(value: [u16; 4]) -> Self {
        Value::Color(value)
    }
}

const fn pad(len: usize) -> usize {
    (4 - (len % 4)) % 4
}

/// XSETTINGS Name validation error
#[derive(Debug, thiserror::Error)]
pub enum NameError {
    /// Name contained an invalid character. Only a-z, A-Z, 0-9, /, _ are allowed.
    #[error("Name contained an invalid character. Only a-z, A-Z, 0-9, /, _ are allowed.")]
    DisallowedCharacter,
    /// Name started or ended on a slash.
    #[error("Name started or ended on a slash.")]
    SlashAtStartOrEnd,
    /// Name contained two consecutive slashes.
    #[error("Name contained two consecutive slashes.")]
    DoubleSlash,
    /// Name contained a number at the start or immediately following a slash.
    #[error("Name contained a number at the start or immediately following a slash.")]
    LeadingNumber,
    /// Name was empty.
    #[error("Name was empty.")]
    EmptyName,
}

impl XSettings {
    pub(super) fn new(atoms: &super::Atoms) -> XSettings {
        XSettings {
            window: None,
            atoms: *atoms,
            values: HashMap::default(),
            current_serial: 0,
        }
    }

    /// Whether `window` is the one this window manager publishes its settings on.
    pub(super) fn is_window(&self, window: Window) -> bool {
        self.window.as_ref().is_some_and(|own| **own == window)
    }

    /// Whether this window manager is the XSETTINGS manager of the screen.
    pub(super) fn is_manager(&self) -> bool {
        self.window.is_some()
    }

    /// Another client took `_XSETTINGS_S0` from `owner`: if that was this window manager's window, it is no manager
    /// any more, and its window goes.
    pub(super) fn selection_cleared(&mut self, owner: Window) {
        if self.is_window(owner) {
            debug!(window = owner, "Another XSETTINGS manager took the selection");
            self.window = None;
        }
    }

    /// Becomes the XSETTINGS manager of the screen with the settings unless another client is one.
    fn manage(&mut self, conn: &Arc<RustConnection>, screen: &Screen) -> Result<(), ConnectionError> {
        let win = match conn.generate_id() {
            Ok(win) => win,
            Err(ReplyOrIdError::ConnectionError(err)) => return Err(err),
            Err(err) => {
                warn!(?err, "Could not become the XSETTINGS manager");
                return Ok(());
            }
        };
        // Nobody may take the selection between the look at its owner and the taking.
        conn.grab_server()?;
        let owner = conn.get_selection_owner(self.atoms._XSETTINGS_S0)?.reply();
        let owner = match owner {
            Ok(reply) => reply.owner,
            Err(err) => {
                let _ = conn.ungrab_server();
                return match err {
                    ReplyError::ConnectionError(err) => Err(err),
                    ReplyError::X11Error(err) => {
                        warn!(?err, "Could not become the XSETTINGS manager");
                        Ok(())
                    }
                };
            }
        };
        if owner != x11rb::NONE {
            conn.ungrab_server()?;
            debug!(
                owner,
                "Another client is the XSETTINGS manager, leaving it the selection"
            );
            return Ok(());
        }
        conn.create_window(
            screen.root_depth,
            win,
            screen.root,
            // x, y, width, height, border width
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_OUTPUT,
            x11rb::COPY_FROM_PARENT,
            &Default::default(),
        )?;
        self.window = Some(OwnedX11Window::new(win, conn));
        // The settings are there before any client learns of the manager.
        self.publish(conn)?;
        conn.set_selection_owner(win, self.atoms._XSETTINGS_S0, x11rb::CURRENT_TIME)?;
        conn.ungrab_server()?;
        // Clients that are already there look for the new manager only when told (ICCCM 2.8, manager selections).
        conn.send_event(
            false,
            screen.root,
            EventMask::STRUCTURE_NOTIFY,
            ClientMessageEvent::new(
                32,
                screen.root,
                self.atoms.MANAGER,
                [x11rb::CURRENT_TIME, self.atoms._XSETTINGS_S0, win, 0, 0],
            ),
        )?;
        debug!(window = win, "Created XSettings window");
        Ok(())
    }

    pub fn set(&mut self, name: impl Into<String>, value: impl Into<Value>) -> Result<(), NameError> {
        let name = name.into();
        if name
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '/' || c == '_'))
            .is_some()
        {
            return Err(NameError::DisallowedCharacter);
        }
        if name.is_empty() {
            return Err(NameError::EmptyName);
        }
        if name.starts_with('/') || name.ends_with('/') {
            return Err(NameError::SlashAtStartOrEnd);
        }
        if name.split('/').any(str::is_empty) {
            return Err(NameError::DoubleSlash);
        }
        if name
            .split('/')
            .any(|s| str::starts_with(s, |c: char| c.is_ascii_digit()))
        {
            return Err(NameError::LeadingNumber);
        }

        self.values.insert(
            name,
            Setting {
                val: value.into(),
                last_changed_serial: self.current_serial,
            },
        );

        Ok(())
    }

    #[allow(dead_code)]
    pub fn get<Q>(&self, name: &Q) -> Option<&Value>
    where
        Q: Hash + Eq + ?Sized,
        String: Borrow<Q>,
    {
        self.values.get(name).map(|setting| &setting.val)
    }

    pub fn remove<Q>(&mut self, name: &Q) -> Option<Value>
    where
        Q: Hash + Eq + ?Sized,
        String: Borrow<Q>,
    {
        self.values.remove(name).map(|setting| setting.val)
    }

    pub fn clear(&mut self) {
        self.values.clear();
    }

    fn serialize(&mut self) -> Vec<u8> {
        let mut data = Vec::new();

        if cfg!(target_endian = "little") {
            data.push(0);
        } else {
            data.push(1);
        }
        data.extend_from_slice(&[0u8; 3]);
        data.extend_from_slice(&self.current_serial.to_ne_bytes());
        data.extend_from_slice(&(self.values.len() as i32).to_ne_bytes());

        for (name, setting) in self.values.iter() {
            debug_assert!(name.is_ascii());
            let name = name.as_bytes();

            data.extend(&setting.val._type().to_ne_bytes());
            data.push(0u8);
            data.extend(&(name.len() as u16).to_ne_bytes());
            data.extend(name);
            data.extend(std::iter::repeat_n(0u8, pad(name.len())));
            data.extend(&setting.last_changed_serial.to_ne_bytes());

            setting.val.serialize(&mut data);
        }

        self.current_serial = self.current_serial.wrapping_add(1);

        data
    }

    /// Publishes the settings, after becoming the XSETTINGS manager if no other client is one. Without becoming it,
    /// they wait for a later update.
    pub(super) fn update(
        &mut self,
        conn: &Arc<RustConnection>,
        screen: &Screen,
    ) -> Result<(), ConnectionError> {
        if self.window.is_some() {
            self.publish(conn)
        } else {
            self.manage(conn, screen)
        }
    }

    /// Publishes the settings if this window manager is the XSETTINGS manager.
    pub(super) fn publish(&mut self, conn: &RustConnection) -> Result<(), ConnectionError> {
        let Some(window) = self.window.as_ref().map(|window| **window) else {
            return Ok(());
        };
        conn.change_property8(
            PropMode::REPLACE,
            window,
            self.atoms._XSETTINGS_SETTINGS,
            self.atoms._XSETTINGS_SETTINGS,
            &self.serialize(),
        )
        .map(|_| ())
    }
}

impl Value {
    fn _type(&self) -> i8 {
        match self {
            Value::Integer(_) => 0,
            Value::String(_) => 1,
            Value::Color(_) => 2,
        }
    }

    fn serialize(&self, data: &mut Vec<u8>) {
        match self {
            Value::Integer(val) => {
                data.extend(&val.to_ne_bytes());
            }
            Value::String(val) => {
                let val = val.as_bytes();
                data.extend(&(val.len() as u32).to_ne_bytes());
                data.extend(val);
                data.extend(std::iter::repeat_n(0u8, pad(val.len())));
            }
            Value::Color(val) => {
                for component in val {
                    data.extend(&component.to_ne_bytes());
                }
            }
        }
    }
}
