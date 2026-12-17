use anyhow::{anyhow, Result};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// Typed result of a paste attempt so the UI never misreports a clipboard write
/// failure as "Copied to clipboard".
pub enum PasteOutcome {
    /// Only Windows and macOS can inject keystrokes; other targets always copy.
    #[cfg_attr(not(any(windows, target_os = "macos")), allow(dead_code))]
    Pasted,
    /// Could not safely inject into the target window, so the dictation was
    /// verified-written to the clipboard for manual paste.
    CopiedToClipboard(String),
}

pub fn manual_paste_pill() -> &'static str {
    if cfg!(target_os = "macos") {
        "Copied - press Cmd+V"
    } else {
        "Copied - press Ctrl+V"
    }
}

/// Single clipboard owner across overlapping pastes.
/// Preserves the user's TRUE pre-dictation clipboard snapshot ONLY while the OS
/// clipboard sequence counter still matches our previous temporary write.
struct ClipboardOwnerState {
    original: Option<String>,
    generation: u64,
    expected_change_count: u64,
}

fn clipboard_owner() -> &'static Mutex<ClipboardOwnerState> {
    static OWNER: OnceLock<Mutex<ClipboardOwnerState>> = OnceLock::new();
    OWNER.get_or_init(|| {
        Mutex::new(ClipboardOwnerState {
            original: None,
            generation: 0,
            expected_change_count: 0,
        })
    })
}

/// Paste text into the window that was focused when recording started.
pub fn paste(text: &str, target_hwnd: u64) -> Result<PasteOutcome> {
    type_text(text, target_hwnd)
}

/// Put `text` on the clipboard for the user to paste manually, with the same retries
/// and owner coordination as paste so a pending restore can never clobber it.
pub fn copy_text(text: &str) -> Result<()> {
    write_clipboard_owned(text, false).map(|_| ())
}

/// Write `text` to the clipboard with retries so transient lock contention
/// (Clipboard History, Electron apps, browsers) never silently drops text.
/// If `preserve_for_restore` is true, reuses a pending pre-dictation snapshot
/// ONLY if the OS clipboard sequence counter still matches our prior temporary
/// write; otherwise snapshots the user's current clipboard fresh.
fn write_clipboard_owned(text: &str, preserve_for_restore: bool) -> Result<(u64, u64)> {
    use arboard::Clipboard;

    let mut owner = clipboard_owner().lock().unwrap();

    if preserve_for_restore {
        let cur_seq = clipboard_change_count();
        let still_holding_our_temp =
            owner.original.is_some() && cur_seq == owner.expected_change_count;
        if !still_holding_our_temp {
            // Snapshot and verify the OS sequence did not change mid-read
            let pre_seq = clipboard_change_count();
            let snap = Clipboard::new().ok().and_then(|mut cb| cb.get_text().ok());
            if clipboard_change_count() == pre_seq {
                owner.original = snap;
            } else {
                owner.original = Clipboard::new().ok().and_then(|mut cb| cb.get_text().ok());
            }
        }
    } else {
        owner.original = None;
    }

    let mut last_err = String::new();
    let mut wrote = false;
    for attempt in 0..6 {
        match Clipboard::new().and_then(|mut cb| cb.set_text(text)) {
            Ok(()) => {
                wrote = true;
                break;
            }
            Err(e) => {
                last_err = e.to_string();
                if attempt < 5 {
                    std::thread::sleep(Duration::from_millis(15));
                }
            }
        }
    }
    if !wrote {
        return Err(anyhow!("Clipboard write failed after 6 attempts: {last_err}"));
    }

    owner.generation = owner.generation.wrapping_add(1);
    let seq = clipboard_change_count();
    owner.expected_change_count = seq;
    Ok((owner.generation, seq))
}

/// Cancel any pending clipboard restoration so the current dictation remains on
/// the clipboard for the user to paste manually.
#[cfg(any(windows, target_os = "macos"))]
fn keep_current_clipboard() {
    let mut owner = clipboard_owner().lock().unwrap();
    owner.original = None;
    owner.generation = owner.generation.wrapping_add(1);
}

/// Restore previous clipboard contents asynchronously after 450ms, ONLY if no
/// newer paste occurred AND the OS clipboard sequence counter is untouched.
#[cfg(any(windows, target_os = "macos"))]
fn schedule_clipboard_restore(my_gen: u64, expected_seq: u64) {
    std::thread::spawn(move || {
        use arboard::Clipboard;
        std::thread::sleep(Duration::from_millis(450));
        let mut owner = clipboard_owner().lock().unwrap();
        if owner.generation != my_gen {
            return;
        }
        if clipboard_change_count() != expected_seq {
            owner.original = None;
            return;
        }
        if let Some(old_text) = owner.original.take() {
            if let Ok(mut cb) = Clipboard::new() {
                let _ = cb.set_text(&old_text);
            }
        }
    });
}

// ── Windows implementation ────────────────────────────────────────────────────

#[cfg(windows)]
fn clipboard_change_count() -> u64 {
    use windows::Win32::System::DataExchange::GetClipboardSequenceNumber;
    unsafe { GetClipboardSequenceNumber() as u64 }
}

/// Bring `hwnd` to the foreground if needed, using non-blocking `ShowWindowAsync`
/// so an unresponsive minimized target can never hang the paste thread.
#[cfg(windows)]
fn focus_window(hwnd: u64) -> Result<bool> {
    use windows::Win32::Foundation::HWND as WinHWND;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, IsIconic, IsWindow, SetForegroundWindow, ShowWindowAsync, SW_RESTORE,
    };

    let hwnd = WinHWND(hwnd as *mut std::ffi::c_void);
    unsafe {
        if !IsWindow(hwnd).as_bool() {
            return Err(anyhow!("Target window closed"));
        }
        if GetForegroundWindow() == hwnd {
            return Ok(false);
        }
        if IsIconic(hwnd).as_bool() {
            let _ = ShowWindowAsync(hwnd, SW_RESTORE);
        }
        let _ = SetForegroundWindow(hwnd);
    }
    Ok(true)
}

#[cfg(windows)]
fn is_foreground(hwnd: u64) -> bool {
    use windows::Win32::Foundation::HWND as WinHWND;
    use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, IsWindow};
    let h = WinHWND(hwnd as *mut std::ffi::c_void);
    unsafe { IsWindow(h).as_bool() && GetForegroundWindow() == h }
}

#[cfg(windows)]
fn release_modifiers() {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT,
        KEYBD_EVENT_FLAGS, KEYEVENTF_KEYUP, VIRTUAL_KEY,
    };

    let modifier_vks: [u16; 8] = [0xA4, 0xA5, 0xA2, 0xA3, 0xA0, 0xA1, 0x5B, 0x5C];

    let key_ups: Vec<INPUT> = modifier_vks
        .iter()
        .filter(|&&vk| unsafe { (GetAsyncKeyState(vk as i32) as u16 & 0x8000) != 0 })
        .map(|&vk| INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    wScan: 0,
                    dwFlags: KEYBD_EVENT_FLAGS(KEYEVENTF_KEYUP.0),
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        })
        .collect();

    if !key_ups.is_empty() {
        unsafe {
            let _ = SendInput(&key_ups, std::mem::size_of::<INPUT>() as i32);
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

#[cfg(windows)]
fn type_text(text: &str, target_hwnd: u64) -> Result<PasteOutcome> {
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYBD_EVENT_FLAGS,
        KEYEVENTF_KEYUP, VIRTUAL_KEY,
    };

    if target_hwnd == 0 {
        write_clipboard_owned(text, false)?;
        return Ok(PasteOutcome::CopiedToClipboard(
            "No target window captured".into(),
        ));
    }

    match focus_window(target_hwnd) {
        Ok(true) => std::thread::sleep(Duration::from_millis(100)),
        Ok(false) => {}
        Err(reason) => {
            write_clipboard_owned(text, false)?;
            return Ok(PasteOutcome::CopiedToClipboard(reason.to_string()));
        }
    }

    release_modifiers();

    // Verify target window is foreground before touching clipboard / sending Ctrl+V
    if !is_foreground(target_hwnd) {
        write_clipboard_owned(text, false)?;
        return Ok(PasteOutcome::CopiedToClipboard(
            "Target window not active".into(),
        ));
    }

    let (my_gen, expected_seq) = write_clipboard_owned(text, true)?;

    // Brief settle for target window clipboard observers
    std::thread::sleep(Duration::from_millis(15));

    // Verify clipboard ownership FIRST so a simultaneous clipboard overwrite + focus
    // change never falsely reports `CopiedToClipboard` or pastes unrelated contents.
    if clipboard_change_count() != expected_seq {
        return Err(anyhow!(
            "Clipboard changed externally during paste; aborted Ctrl+V"
        ));
    }
    if !is_foreground(target_hwnd) {
        keep_current_clipboard();
        return Ok(PasteOutcome::CopiedToClipboard(
            "Window focus changed before paste".into(),
        ));
    }

    let vk_control = VIRTUAL_KEY(0xA2); // VK_LCONTROL
    let vk_v = VIRTUAL_KEY(0x56); // VK_V

    let inputs = [
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk_control,
                    wScan: 0,
                    dwFlags: KEYBD_EVENT_FLAGS(0),
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        },
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk_v,
                    wScan: 0,
                    dwFlags: KEYBD_EVENT_FLAGS(0),
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        },
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk_v,
                    wScan: 0,
                    dwFlags: KEYBD_EVENT_FLAGS(KEYEVENTF_KEYUP.0),
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        },
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk_control,
                    wScan: 0,
                    dwFlags: KEYBD_EVENT_FLAGS(KEYEVENTF_KEYUP.0),
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        },
    ];

    let sent = unsafe { SendInput(&inputs, std::mem::size_of::<INPUT>() as i32) };
    if sent != inputs.len() as u32 {
        keep_current_clipboard();
        return Ok(PasteOutcome::CopiedToClipboard(format!(
            "SendInput injected {sent}/{} events (target window may be elevated)",
            inputs.len()
        )));
    }

    schedule_clipboard_restore(my_gen, expected_seq);
    Ok(PasteOutcome::Pasted)
}

// ── macOS implementation ─────────────────────────────────────────────────────

#[cfg(target_os = "macos")]
fn clipboard_change_count() -> u64 {
    use objc::{class, msg_send, sel, sel_impl};
    unsafe {
        let pb: *mut objc::runtime::Object = msg_send![class!(NSPasteboard), generalPasteboard];
        if pb.is_null() {
            return 0;
        }
        let count: isize = msg_send![pb, changeCount];
        count as u64
    }
}

#[cfg(target_os = "macos")]
fn frontmost_pid() -> u64 {
    use objc::{class, msg_send, sel, sel_impl};
    unsafe {
        let workspace: *mut objc::runtime::Object = msg_send![class!(NSWorkspace), sharedWorkspace];
        let app: *mut objc::runtime::Object = msg_send![workspace, frontmostApplication];
        if app.is_null() {
            return 0;
        }
        let pid: i32 = msg_send![app, processIdentifier];
        pid as u64
    }
}

#[cfg(target_os = "macos")]
fn focus_window(pid: u64) -> Result<bool> {
    use objc::{class, msg_send, sel, sel_impl};
    if frontmost_pid() == pid {
        return Ok(false);
    }
    unsafe {
        let cls = class!(NSRunningApplication);
        let app: *mut objc::runtime::Object =
            msg_send![cls, runningApplicationWithProcessIdentifier: pid as i32];
        if app.is_null() {
            return Err(anyhow!("Target application closed"));
        }
        let activated: bool = msg_send![app, activateWithOptions: 0x2u64];
        if !activated {
            return Err(anyhow!("Could not activate target application"));
        }
    }
    Ok(true)
}

#[cfg(target_os = "macos")]
fn type_text(text: &str, target_pid: u64) -> Result<PasteOutcome> {
    use core_graphics::event::{CGEvent, CGEventFlags, CGKeyCode};
    use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};

    if target_pid == 0 {
        write_clipboard_owned(text, false)?;
        return Ok(PasteOutcome::CopiedToClipboard(
            "No target application captured".into(),
        ));
    }

    if !crate::hotkey::check_accessibility() {
        write_clipboard_owned(text, false)?;
        return Ok(PasteOutcome::CopiedToClipboard(
            "Accessibility permission required".into(),
        ));
    }

    match focus_window(target_pid) {
        Ok(true) => std::thread::sleep(Duration::from_millis(100)),
        Ok(false) => {}
        Err(reason) => {
            write_clipboard_owned(text, false)?;
            return Ok(PasteOutcome::CopiedToClipboard(reason.to_string()));
        }
    }
    if frontmost_pid() != target_pid {
        write_clipboard_owned(text, false)?;
        return Ok(PasteOutcome::CopiedToClipboard(
            "Target application not active".into(),
        ));
    }

    // Build BOTH synthetic Cmd+V events BEFORE touching clipboard or posting either
    let source = CGEventSource::new(CGEventSourceStateID::HIDSystemState)
        .map_err(|_| anyhow!("Failed to create CGEventSource"))?;
    let v_keycode: CGKeyCode = 9; // 'v' key on macOS
    let key_down = CGEvent::new_keyboard_event(source.clone(), v_keycode, true)
        .map_err(|_| anyhow!("Failed to construct Cmd+V key-down event"))?;
    let key_up = CGEvent::new_keyboard_event(source, v_keycode, false)
        .map_err(|_| anyhow!("Failed to construct Cmd+V key-up event"))?;
    key_down.set_flags(CGEventFlags::CGEventFlagCommand);
    key_up.set_flags(CGEventFlags::CGEventFlagCommand);

    let (my_gen, expected_seq) = write_clipboard_owned(text, true)?;

    std::thread::sleep(Duration::from_millis(15));

    if clipboard_change_count() != expected_seq {
        return Err(anyhow!(
            "Clipboard changed externally during paste; aborted Cmd+V"
        ));
    }
    if frontmost_pid() != target_pid {
        keep_current_clipboard();
        return Ok(PasteOutcome::CopiedToClipboard(
            "Window focus changed before paste".into(),
        ));
    }

    key_down.post(core_graphics::event::CGEventTapLocation::HID);
    key_up.post(core_graphics::event::CGEventTapLocation::HID);

    schedule_clipboard_restore(my_gen, expected_seq);
    Ok(PasteOutcome::Pasted)
}

// ── Fallback stubs (Linux, etc.) ─────────────────────────────────────────────

#[cfg(not(any(windows, target_os = "macos")))]
fn clipboard_change_count() -> u64 {
    0
}

/// No keystroke injection on this platform: hand the text over via the clipboard.
#[cfg(not(any(windows, target_os = "macos")))]
fn type_text(text: &str, _target_hwnd: u64) -> Result<PasteOutcome> {
    write_clipboard_owned(text, false)?;
    Ok(PasteOutcome::CopiedToClipboard(
        "Auto-paste is not supported on this platform".into(),
    ))
}
