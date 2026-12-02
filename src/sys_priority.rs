//! Process & thread priority management + Windows 11 EcoQoS (Efficiency Mode) shield.
//! Keeps Phonix responsive when minimized to tray or when the host system is under heavy load.

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use windows::Win32::Foundation::{CloseHandle, HANDLE};
    use windows::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentThread, OpenProcess, ProcessPowerThrottling,
        SetPriorityClass, SetProcessInformation, SetThreadPriority, ABOVE_NORMAL_PRIORITY_CLASS,
        HIGH_PRIORITY_CLASS, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        PROCESS_POWER_THROTTLING_STATE, PROCESS_SET_INFORMATION, THREAD_PRIORITY_ABOVE_NORMAL,
    };

    /// Disable Windows 11 EcoQoS (Efficiency Mode) and timer-resolution throttling
    /// on the target process handle.
    unsafe fn disable_ecoqos(handle: HANDLE) -> bool {
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
            StateMask: 0,
        };
        SetProcessInformation(
            handle,
            ProcessPowerThrottling,
            &state as *const _ as *const c_void,
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        )
        .is_ok()
    }

    pub fn apply_process_priority() -> String {
        unsafe {
            let proc = GetCurrentProcess();
            let eco_off = disable_ecoqos(proc);
            let prio_label = if SetPriorityClass(proc, HIGH_PRIORITY_CLASS).is_ok() {
                "HIGH"
            } else if SetPriorityClass(proc, ABOVE_NORMAL_PRIORITY_CLASS).is_ok() {
                "ABOVE_NORMAL"
            } else {
                "DEFAULT"
            };
            let eco_label = if eco_off { "OFF" } else { "ERR" };
            format!("priority={prio_label} ecoqos={eco_label}")
        }
    }

    pub fn boost_current_thread() -> bool {
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL).is_ok() }
    }

    pub fn boost_child_pid(pid: u32) {
        unsafe {
            if let Ok(handle) = OpenProcess(PROCESS_SET_INFORMATION, false, pid) {
                let _ = disable_ecoqos(handle);
                let _ = SetPriorityClass(handle, ABOVE_NORMAL_PRIORITY_CLASS);
                let _ = CloseHandle(handle);
            }
        }
    }
}

/// Disable Windows EcoQoS throttling and elevate the process priority class.
#[allow(dead_code)]
pub fn apply_process_priority() -> String {
    #[cfg(windows)]
    {
        win::apply_process_priority()
    }
    #[cfg(not(windows))]
    {
        "priority=default (non-windows)".to_string()
    }
}

/// Elevate the calling thread's scheduling priority above normal.
pub fn boost_current_thread() -> bool {
    #[cfg(windows)]
    {
        win::boost_current_thread()
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Disable EcoQoS and elevate priority for a spawned child process (e.g. local whisper-server).
pub fn boost_child_pid(pid: u32) {
    #[cfg(windows)]
    {
        win::boost_child_pid(pid);
    }
    #[cfg(not(windows))]
    {
        let _ = pid;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_priority_and_thread_boost_succeed() {
        let diag = apply_process_priority();
        assert!(!diag.is_empty());
        let boosted = boost_current_thread();
        assert!(boosted);
        #[cfg(windows)]
        {
            assert!(
                diag.contains("priority=HIGH") || diag.contains("priority=ABOVE_NORMAL"),
                "unexpected priority diag: {diag}"
            );
            assert!(
                diag.contains("ecoqos=OFF"),
                "expected EcoQoS disabled on Windows, got: {diag}"
            );
        }
    }
}
