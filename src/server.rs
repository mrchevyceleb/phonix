use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(windows)]
use std::os::windows::process::CommandExt;
// CREATE_NO_WINDOW — prevents Python from opening a console window
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x08000000;

pub struct WhisperServer {
    child: Option<Child>,
    log_path: Option<PathBuf>,
    launch_token: String,
}

impl WhisperServer {
    pub fn new() -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Self {
            child: None,
            log_path: None,
            launch_token: format!("{}-{nanos:x}", std::process::id()),
        }
    }

    pub fn launch_token(&self) -> &str {
        &self.launch_token
    }

    /// Kill ONLY leftover Phonix-managed whisper-server processes from previous
    /// crashed runs. Requires BOTH the `whisper-server/server.py` path AND
    /// Phonix's `--token` flag so a manually launched standalone server is never touched.
    pub fn kill_stale() {
        #[cfg(windows)]
        {
            let _ = Command::new("powershell")
                .args([
                    "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process -Filter \"(Name='python.exe' OR Name='pythonw.exe') AND CommandLine like '%--token %' AND (CommandLine like '%whisper-server\\\\server.py%' OR CommandLine like '%whisper-server/server.py%')\" | ForEach-Object { taskkill /F /T /PID $_.ProcessId 2>$null }",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        #[cfg(target_os = "macos")]
        {
            let _ = Command::new("sh")
                .args(["-c", "pkill -9 -f 'whisper-server[/\\\\]server\\.py.*--token ' 2>/dev/null"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }

    /// Explicitly terminate ONLY this Phonix instance's owned child process tree.
    pub fn stop(&mut self) {
        let Some(child) = self.child.take() else {
            return;
        };
        let pid = child.id();

        #[cfg(windows)]
        {
            let _ = Command::new("taskkill")
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        #[cfg(not(windows))]
        {
            let _ = Command::new("kill")
                .args(["-TERM", &pid.to_string()])
                .status();
        }
    }

    /// Spawn the whisper server. Blocks briefly to install deps, then returns.
    /// Server readiness is checked separately via `wait_until_ready`.
    pub fn start(&mut self, server_py: &PathBuf, model_arg: Option<&str>) -> Result<(), String> {
        let (exe, pre_args, has_deps) = find_python()
            .ok_or_else(|| "Python not found. Install Python 3.x from python.org.".to_string())?;

        // Auto-install Flask + faster-whisper only if they're not already importable.
        // Skipping pip when deps exist saves 5-10s on every startup.
        if !has_deps {
            let req = server_py.parent().unwrap().join("requirements.txt");
            if req.exists() {
                let mut cmd = Command::new(&exe);
                cmd.args(&pre_args);
                cmd.args(["-m", "pip", "install", "-r"]);
                cmd.arg(&req);
                cmd.arg("--quiet");
                cmd.stdout(Stdio::null());
                cmd.stderr(Stdio::null());
                #[cfg(windows)]
                cmd.creation_flags(CREATE_NO_WINDOW);
                let _ = cmd.status(); // best-effort, ignore errors
            }
        }

        // Write BOTH stdout and stderr to server.log so startup, CUDA detection,
        // fallback messages, and per-request timings are all captured cleanly
        // without blocking on an unread OS pipe buffer.
        let log_path = server_py.parent().unwrap().join("server.log");
        let log_file = std::fs::File::create(&log_path)
            .map_err(|e| format!("Failed to create server log: {e}"))?;
        let stdout_cfg = log_file
            .try_clone()
            .map(Stdio::from)
            .unwrap_or_else(|_| Stdio::null());

        let mut cmd = Command::new(&exe);
        cmd.args(&pre_args);
        cmd.arg(server_py);
        if let Some(model) = model_arg {
            cmd.args(["--model", model]);
        }
        cmd.args(["--token", &self.launch_token]);
        cmd.env("PYTHONIOENCODING", "utf-8");
        cmd.env("PYTHONUTF8", "1");
        cmd.stdout(stdout_cfg);
        cmd.stderr(Stdio::from(log_file));
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn whisper server: {e}"))?;

        crate::sys_priority::boost_child_pid(child.id());
        self.child = Some(child);
        self.log_path = Some(log_path);
        Ok(())
    }

    /// Check if the server process exited early. Returns the log output if it did.
    pub fn check_early_exit(&mut self) -> Option<String> {
        let child = self.child.as_mut()?;
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut log_output = String::new();
                if let Some(ref path) = self.log_path {
                    if let Ok(bytes) = std::fs::read(path) {
                        log_output = String::from_utf8_lossy(&bytes).into_owned();
                    }
                }
                if log_output.trim().is_empty() {
                    Some(format!("Server exited with {status}"))
                } else {
                    let snippet: String = log_output.chars().take(1000).collect();
                    Some(format!("Server crashed: {snippet}"))
                }
            }
            _ => None,
        }
    }

    /// Poll 127.0.0.1:8080 until THIS spawned server answers /health with our token.
    /// Returns Ok after the server is up, Err if it times out.
    #[allow(dead_code)]
    pub fn wait_until_ready(&mut self, timeout: Duration) -> Result<(), String> {
        let start = Instant::now();
        let token = self.launch_token.clone();
        loop {
            if let Some(err) = self.check_early_exit() {
                return Err(err);
            }
            if is_server_ready(&token) {
                return Ok(());
            }
            if start.elapsed() > timeout {
                return Err(
                    "Whisper server did not start in time. Check whisper-server/server.log.".to_string()
                );
            }
            std::thread::sleep(Duration::from_millis(400));
        }
    }
}

impl Drop for WhisperServer {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Find whisper-server/server.py relative to the running executable.
pub fn find_server_py() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let exe_dir = exe.parent()?;

    // Release build: whisper-server/ sits next to phonix.exe
    let p = exe_dir.join("whisper-server").join("server.py");
    if p.exists() {
        return Some(p);
    }

    // macOS .app bundle: binary is at Phonix.app/Contents/MacOS/phonix
    // Resources are at Phonix.app/Contents/Resources/
    let p = exe_dir
        .parent()  // Contents/MacOS -> Contents
        .map(|d| d.join("Resources").join("whisper-server").join("server.py"));
    if let Some(p) = p {
        if p.exists() {
            return Some(p);
        }
    }

    // Dev build: exe is at target/debug/ or target/release/ — go up to workspace root
    let p = exe_dir
        .parent()?
        .parent()?
        .join("whisper-server")
        .join("server.py");
    if p.exists() {
        return Some(p);
    }

    None
}

/// Public wrapper for use by the health-poll thread in main.rs.
pub fn is_server_ready_public(expected_token: &str) -> bool {
    is_server_ready(expected_token)
}

/// Send a real HTTP GET /health and return true ONLY if the HTTP status is 200
/// and the response body exactly matches this spawned Phonix server's token.
/// Prevents false positives when another service on port 8080 returns `200 {"status":"ok"}`.
fn is_server_ready(expected_token: &str) -> bool {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let deadline = Instant::now() + Duration::from_millis(1200);
    let Ok(mut stream) = TcpStream::connect_timeout(
        &"127.0.0.1:8080".parse().unwrap(),
        Duration::from_millis(300),
    ) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(400)));
    let _ = stream.write_all(b"GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n");
    let mut buf = Vec::with_capacity(512);
    let mut tmp = [0u8; 512];
    while Instant::now() < deadline {
        match stream.read(&mut tmp) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.len() >= 4096 {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let response = String::from_utf8_lossy(&buf);
    let Some((headers, body)) = response.split_once("\r\n\r\n") else {
        return false;
    };
    let status_ok = headers
        .lines()
        .next()
        .map(|line| {
            let mut parts = line.split_whitespace();
            let proto = parts.next().unwrap_or("");
            let code = parts.next().unwrap_or("");
            proto.starts_with("HTTP/1.") && code == "200"
        })
        .unwrap_or(false);
    let expected_body = format!("phonix-whisper-ok:{expected_token}");
    status_ok && body == expected_body
}

#[derive(PartialEq, Eq)]
enum PythonCaps {
    MissingDeps,
    CpuDeps,
    CudaDeps,
}

/// Probe whether a Python interpreter can import flask + faster_whisper, and
/// whether ctranslate2 sees at least one CUDA GPU.
fn probe_python_caps(exe: &str, pre_args: &[String]) -> PythonCaps {
    let mut cmd = Command::new(exe);
    cmd.args(pre_args);
    cmd.args([
        "-c",
        "import sys, flask, faster_whisper, ctranslate2; sys.exit(0 if ctranslate2.get_cuda_device_count() > 0 else 2)",
    ]);
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::null());
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    match cmd.status().ok().and_then(|s| s.code()) {
        Some(0) => PythonCaps::CudaDeps,
        Some(2) => PythonCaps::CpuDeps,
        _ => PythonCaps::MissingDeps,
    }
}

/// Find the best working Python executable.
/// Priority:
///   1. Python with flask + faster_whisper + CUDA GPU visible
///   2. Python with flask + faster_whisper (CPU)
///   3. First working Python (will pip-install requirements.txt)
/// Returns `(exe, pre_args, has_deps)`.
fn find_python() -> Option<(String, Vec<String>, bool)> {
    let candidates: &[(&str, &[&str])] = &[
        ("py", &["-3.13"]),
        ("py", &["-3.12"]),
        ("py", &["-3.11"]),
        ("py", &["-3.10"]),
        ("py", &[]),
        ("python3", &[]),
        ("python", &[]),
    ];

    let mut first_cpu_deps: Option<(String, Vec<String>)> = None;
    let mut first_working: Option<(String, Vec<String>)> = None;

    for (exe, args) in candidates {
        let mut cmd = Command::new(exe);
        cmd.args(*args)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);

        let ok = cmd.status().map(|s| s.success()).unwrap_or(false);
        if !ok {
            continue;
        }

        let owned_args: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        match probe_python_caps(exe, &owned_args) {
            PythonCaps::CudaDeps => return Some((exe.to_string(), owned_args, true)),
            PythonCaps::CpuDeps => {
                if first_cpu_deps.is_none() {
                    first_cpu_deps = Some((exe.to_string(), owned_args));
                }
            }
            PythonCaps::MissingDeps => {
                if first_working.is_none() {
                    first_working = Some((exe.to_string(), owned_args));
                }
            }
        }
    }

    if let Some((exe, args)) = first_cpu_deps {
        return Some((exe, args, true));
    }
    first_working.map(|(exe, args)| (exe, args, false))
}
