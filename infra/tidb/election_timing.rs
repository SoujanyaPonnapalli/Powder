//! Optional calibration-only capture, called once at the actual Leader assignment.
//! No logger/transport changes. Captured times precede locking and file I/O.
//! Set POWDER_ELECTION_TRACE_DIR to an owned tmpfs directory before process start.

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod linux {
    use std::fs::{File, OpenOptions};
    use std::io::{self, Write};
    use std::os::raw::{c_int, c_long};
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};

    #[repr(C)]
    struct Timespec { sec: c_long, nsec: c_long }
    unsafe extern "C" {
        fn clock_gettime(clock: c_int, ts: *mut Timespec) -> c_int;
    }

    fn nanos(clock: c_int) -> io::Result<u64> {
        let mut ts = Timespec { sec: 0, nsec: 0 };
        // Linux CLOCK_REALTIME=0, CLOCK_MONOTONIC=1, on the benchmark's x86-64 ABI.
        if unsafe { clock_gettime(clock, &mut ts) } != 0 {
            return Err(io::Error::last_os_error());
        }
        if ts.sec < 0 || !(0..1_000_000_000).contains(&ts.nsec) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid clock value"));
        }
        Ok(ts.sec as u64 * 1_000_000_000 + ts.nsec as u64)
    }

    #[derive(Clone, Copy)]
    struct Capture { wall: u64, mono_lo: u64, mono_hi: u64 }

    fn capture() -> io::Result<Capture> {
        let mono_lo = nanos(1)?;
        let wall = nanos(0)?;
        let mono_hi = nanos(1)?;
        Ok(Capture { wall, mono_lo, mono_hi })
    }

    fn append(file: &mut File, peer: u64, term: u64, t: Capture) -> io::Result<()> {
        let line = format!("{},{},{},{},{}\n", peer, term, t.wall, t.mono_lo, t.mono_hi);
        file.write_all(line.as_bytes())
    }

    static FILE: OnceLock<Option<Mutex<File>>> = OnceLock::new();

    pub(super) fn record(peer: u64, term: u64) {
        // First operations after entering the hook: never timestamp a later flush.
        let captured = capture();
        let writer = FILE.get_or_init(|| {
            std::env::var_os("POWDER_ELECTION_TRACE_DIR").map(|dir| {
                assert!(!dir.is_empty(), "empty election trace directory");
                let path = PathBuf::from(dir).join(format!("leader-{}.csv", std::process::id()));
                let mut file = OpenOptions::new().write(true).append(true).create_new(true)
                    .mode(0o600).open(path).expect("cannot create election capture file");
                writeln!(file, "peer_id,term,wall_ns,mono_before_ns,mono_after_ns")
                    .expect("cannot initialize election capture file");
                Mutex::new(file)
            })
        });
        if let Some(writer) = writer {
            // An I/O failure is fatal in this opt-in calibration mode, so it cannot
            // silently turn missing transition records into valid measurements.
            let t = captured.expect("cannot read election capture clock");
            append(&mut writer.lock().expect("election capture lock poisoned"), peer, term, t)
                .expect("cannot append election capture record");
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn captures_wall_clock_with_a_monotonic_bracket() {
            let t = capture().unwrap();
            assert!(t.wall > 1_000_000_000_000_000_000);
            assert!(t.mono_hi >= t.mono_lo);
        }
        #[test]
        fn appends_captured_values_not_write_time() {
            let path = std::env::temp_dir().join(format!("election-capture-test-{}", std::process::id()));
            let mut file = OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
            let t = Capture { wall: 111, mono_lo: 22, mono_hi: 23 };
            append(&mut file, 7, 9, t).unwrap();
            drop(file);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "7,9,111,22,23\n");
            std::fs::remove_file(path).unwrap();
        }
    }
}

pub(crate) fn record_leader(peer: u64, term: u64) {
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    linux::record(peer, term);
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    let _ = (peer, term);
}
