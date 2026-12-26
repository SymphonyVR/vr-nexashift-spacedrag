use core::ffi::c_void;
use core::fmt::{self, Write};
use core::sync::atomic::{AtomicBool, Ordering};

static RUNNING: AtomicBool = AtomicBool::new(true);

#[inline]
pub fn is_running() -> bool {
    RUNNING.load(Ordering::Acquire)
}

#[inline]
pub fn request_stop() {
    RUNNING.store(false, Ordering::Release);
    imp::signal_stop_event();
}

pub struct StackBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackBuf<N> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0; N],
            len: 0,
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> bool {
        if self.len + bytes.len() > N {
            return false;
        }
        let mut i = 0;
        while i < bytes.len() {
            self.buf[self.len + i] = bytes[i];
            i += 1;
        }
        self.len += bytes.len();
        true
    }

    pub fn push_cstr_end(&mut self) -> bool {
        self.push_bytes(&[0])
    }
}

impl<const N: usize> Write for StackBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if self.push_bytes(s.as_bytes()) {
            Ok(())
        } else {
            Err(fmt::Error)
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessStats {
    pub cpu_time_ns: u64,
    pub cpu_cycles: u64,
    pub private_bytes: u64,
    pub write_bytes: u64,
    pub write_ops: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitOutcome {
    Tick,
    Stop,
    ServerExited,
}

/// Extracts the first string entry inside `<key> : [ "..." ]` of SteamVR's
/// `openvrpaths.vrpath` without allocating or requiring a full JSON parser.
fn parse_vrpath_array_first<'a>(vrpath: &[u8], key: &[u8], out: &'a mut [u8]) -> Option<&'a [u8]> {
    let key_pos = find_subslice(vrpath, key)?;
    let after_key = &vrpath[key_pos + key.len()..];
    let bracket_pos = find_byte(after_key, b'[')?;
    let after_bracket = &after_key[bracket_pos + 1..];
    let quote_start = find_byte(after_bracket, b'"')?;
    let content = &after_bracket[quote_start + 1..];

    let mut out_len = 0usize;
    let mut i = 0usize;
    while i < content.len() {
        let b = content[i];
        if b == b'"' {
            return Some(&out[..out_len]);
        }
        if b == b'\\' {
            i += 1;
            if i >= content.len() {
                return None;
            }
            let esc = content[i];
            let decoded = match esc {
                b'\\' => b'\\',
                b'/' => b'/',
                b'"' => b'"',
                other => other,
            };
            if out_len >= out.len() {
                return None;
            }
            out[out_len] = decoded;
            out_len += 1;
        } else {
            if out_len >= out.len() {
                return None;
            }
            out[out_len] = b;
            out_len += 1;
        }
        i += 1;
    }
    None
}

pub fn parse_vrpath_runtime<'a>(vrpath: &[u8], out: &'a mut [u8]) -> Option<&'a [u8]> {
    parse_vrpath_array_first(vrpath, b"\"runtime\"", out)
}

pub fn parse_vrpath_config<'a>(vrpath: &[u8], out: &'a mut [u8]) -> Option<&'a [u8]> {
    parse_vrpath_array_first(vrpath, b"\"config\"", out)
}

fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let mut i = 0;
    while i < haystack.len() {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let limit = haystack.len() - needle.len() + 1;
    let mut i = 0;
    while i < limit {
        let mut matched = true;
        let mut j = 0;
        while j < needle.len() {
            if haystack[i + j] != needle[j] {
                matched = false;
                break;
            }
            j += 1;
        }
        if matched {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn pop_path_component(path: &[u8]) -> &[u8] {
    let mut end = path.len();
    while end > 0 && (path[end - 1] == b'\\' || path[end - 1] == b'/') {
        end -= 1;
    }
    while end > 0 && path[end - 1] != b'\\' && path[end - 1] != b'/' {
        end -= 1;
    }
    if end > 0 && (path[end - 1] == b'\\' || path[end - 1] == b'/') {
        end -= 1;
    }
    &path[..end]
}

// ============================================================================
// Windows implementation
// ============================================================================
#[cfg(target_os = "windows")]
mod imp {
    use super::*;

    use core::cell::Cell;
    use core::sync::atomic::AtomicIsize;

    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const STD_ERROR_HANDLE: u32 = (-12i32) as u32;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const CREATE_ALWAYS: u32 = 2;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const INVALID_HANDLE_VALUE: isize = -1;
    const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;
    const ERROR_FILE_NOT_FOUND: u32 = 2;
    const ERROR_PATH_NOT_FOUND: u32 = 3;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x0000_0001;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x0000_0008;
    const MEM_COMMIT: u32 = 0x0000_1000;
    const MEM_RESERVE: u32 = 0x0000_2000;
    const MEM_RELEASE: u32 = 0x0000_8000;
    const PAGE_READWRITE: u32 = 0x04;
    const INFINITE: u32 = 0xFFFF_FFFF;
    const WAIT_OBJECT_0: u32 = 0;
    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    const FILE_MAP_READ: u32 = 0x0004;
    const SYNCHRONIZE: u32 = 0x0010_0000;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;

    static STOP_EVENT: AtomicIsize = AtomicIsize::new(0);

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    impl FileTime {
        #[inline]
        fn to_ns(self) -> u64 {
            let ticks100ns = ((self.high as u64) << 32) | (self.low as u64);
            ticks100ns.saturating_mul(100)
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Win32FileAttributeData {
        file_attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        file_size_high: u32,
        file_size_low: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct MemoryBasicInformation {
        base_address: *const c_void,
        allocation_base: *const c_void,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        mem_type: u32,
    }

    impl Default for MemoryBasicInformation {
        fn default() -> Self {
            Self {
                base_address: core::ptr::null(),
                allocation_base: core::ptr::null(),
                allocation_protect: 0,
                partition_id: 0,
                region_size: 0,
                state: 0,
                protect: 0,
                mem_type: 0,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    impl Default for ProcessEntry32W {
        fn default() -> Self {
            Self {
                dw_size: core::mem::size_of::<Self>() as u32,
                cnt_usage: 0,
                th32_process_id: 0,
                th32_default_heap_id: 0,
                th32_module_id: 0,
                cnt_threads: 0,
                th32_parent_process_id: 0,
                pc_pri_class_base: 0,
                dw_flags: 0,
                sz_exe_file: [0; 260],
            }
        }
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(nStdHandle: u32) -> isize;
        fn WriteFile(
            hFile: isize,
            lpBuffer: *const u8,
            nNumberOfBytesToWrite: u32,
            lpNumberOfBytesWritten: *mut u32,
            lpOverlapped: *mut c_void,
        ) -> i32;
        fn ExitProcess(uExitCode: u32) -> !;
        fn GetCommandLineW() -> *const u16;
        fn GetModuleFileNameW(hModule: isize, lpFilename: *mut u16, nSize: u32) -> u32;
        fn GetCurrentDirectoryW(nBufferLength: u32, lpBuffer: *mut u16) -> u32;
        fn GetEnvironmentVariableW(lpName: *const u16, lpBuffer: *mut u16, nSize: u32) -> u32;
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *const c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: isize,
        ) -> isize;
        fn ReadFile(
            hFile: isize,
            lpBuffer: *mut u8,
            nNumberOfBytesToRead: u32,
            lpNumberOfBytesRead: *mut u32,
            lpOverlapped: *mut c_void,
        ) -> i32;
        fn GetLastError() -> u32;
        fn GetFileSizeEx(hFile: isize, lpFileSize: *mut i64) -> i32;
        fn FlushFileBuffers(hFile: isize) -> i32;
        fn DeleteFileW(lpFileName: *const u16) -> i32;
        fn MoveFileExW(
            lpExistingFileName: *const u16,
            lpNewFileName: *const u16,
            dwFlags: u32,
        ) -> i32;
        fn CreateDirectoryW(lpPathName: *const u16, lpSecurityAttributes: *const c_void) -> i32;
        fn VirtualAlloc(
            lpAddress: *mut c_void,
            dwSize: usize,
            flAllocationType: u32,
            flProtect: u32,
        ) -> *mut u8;
        fn VirtualFree(lpAddress: *mut c_void, dwSize: usize, dwFreeType: u32) -> i32;
        fn GetFileAttributesW(lpFileName: *const u16) -> u32;
        fn GetFileAttributesExW(
            lpFileName: *const u16,
            fInfoLevelId: i32,
            lpFileInformation: *mut Win32FileAttributeData,
        ) -> i32;
        fn GetDiskFreeSpaceExW(
            lpDirectoryName: *const u16,
            lpFreeBytesAvailableToCaller: *mut u64,
            lpTotalNumberOfBytes: *mut u64,
            lpTotalNumberOfFreeBytes: *mut u64,
        ) -> i32;
        fn CloseHandle(hObject: isize) -> i32;
        fn LoadLibraryW(lpLibFileName: *const u16) -> isize;
        fn GetProcAddress(hModule: isize, lpProcName: *const u8) -> *const c_void;
        fn FreeLibrary(hLibModule: isize) -> i32;
        fn QueryPerformanceCounter(lpPerformanceCount: *mut i64) -> i32;
        fn QueryPerformanceFrequency(lpFrequency: *mut i64) -> i32;
        fn CreateEventW(
            lpEventAttributes: *const c_void,
            bManualReset: i32,
            bInitialState: i32,
            lpName: *const u16,
        ) -> isize;
        fn SetEvent(hEvent: isize) -> i32;
        fn WaitForSingleObject(hHandle: isize, dwMilliseconds: u32) -> u32;
        fn WaitForMultipleObjects(
            nCount: u32,
            lpHandles: *const isize,
            bWaitAll: i32,
            dwMilliseconds: u32,
        ) -> u32;
        fn CreateWaitableTimerExW(
            lpTimerAttributes: *const c_void,
            lpTimerName: *const u16,
            dwFlags: u32,
            dwDesiredAccess: u32,
        ) -> isize;
        fn SetWaitableTimer(
            hTimer: isize,
            lpDueTime: *const i64,
            lPeriod: i32,
            pfnCompletionRoutine: *const c_void,
            lpArgToCompletionRoutine: *const c_void,
            fResume: i32,
        ) -> i32;
        fn CancelWaitableTimer(hTimer: isize) -> i32;
        fn OpenFileMappingW(dwDesiredAccess: u32, bInheritHandle: i32, lpName: *const u16)
            -> isize;
        fn MapViewOfFile(
            hFileMappingObject: isize,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *const c_void;
        fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
        fn VirtualQuery(
            lpAddress: *const c_void,
            lpBuffer: *mut MemoryBasicInformation,
            dwLength: usize,
        ) -> usize;
        fn OpenProcess(dwDesiredAccess: u32, bInheritHandle: i32, dwProcessId: u32) -> isize;
        fn GetCurrentProcessId() -> u32;
        fn CreateToolhelp32Snapshot(dwFlags: u32, th32ProcessID: u32) -> isize;
        fn Process32FirstW(hSnapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(hSnapshot: isize, lppe: *mut ProcessEntry32W) -> i32;
        fn SetConsoleCtrlHandler(
            handlerRoutine: Option<unsafe extern "system" fn(u32) -> i32>,
            add: i32,
        ) -> i32;
        fn GetCurrentProcess() -> isize;
        fn GetCurrentThread() -> isize;
        fn QueryThreadCycleTime(ThreadHandle: isize, CycleTime: *mut u64) -> i32;
        fn GetProcessTimes(
            hProcess: isize,
            lpCreationTime: *mut FileTime,
            lpExitTime: *mut FileTime,
            lpKernelTime: *mut FileTime,
            lpUserTime: *mut FileTime,
        ) -> i32;
        fn K32GetProcessMemoryInfo(
            process: isize,
            ppsmemCounters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
        fn GetProcessIoCounters(hProcess: isize, lpIoCounters: *mut IoCounters) -> i32;
    }

    unsafe extern "system" fn ctrl_handler(_ctrl_type: u32) -> i32 {
        request_stop();
        1
    }

    pub fn install_signal_handlers() {
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(ctrl_handler), 1);
        }
    }

    pub fn write_stdout(bytes: &[u8]) {
        unsafe {
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            if h != 0 && h != INVALID_HANDLE_VALUE {
                let mut written = 0u32;
                let _ = WriteFile(
                    h,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                    &mut written,
                    core::ptr::null_mut(),
                );
            }
        }
    }

    pub fn write_stderr(bytes: &[u8]) {
        unsafe {
            let h = GetStdHandle(STD_ERROR_HANDLE);
            if h != 0 && h != INVALID_HANDLE_VALUE {
                let mut written = 0u32;
                let _ = WriteFile(
                    h,
                    bytes.as_ptr(),
                    bytes.len() as u32,
                    &mut written,
                    core::ptr::null_mut(),
                );
            }
        }
    }

    pub fn exit_process(code: u32) -> ! {
        unsafe { ExitProcess(code) }
    }

    pub fn abort() -> ! {
        exit_process(101)
    }

    pub struct MonotonicClock {
        freq: u64,
        start: i64,
    }

    impl MonotonicClock {
        pub fn new() -> Self {
            let mut freq = 1i64;
            let mut start = 0i64;
            unsafe {
                let _ = QueryPerformanceFrequency(&mut freq);
                let _ = QueryPerformanceCounter(&mut start);
            }
            Self {
                freq: (freq.max(1)) as u64,
                start,
            }
        }

        #[inline]
        pub fn now_ns(&self) -> u64 {
            let mut now = 0i64;
            unsafe {
                let _ = QueryPerformanceCounter(&mut now);
            }
            let ticks = (now.wrapping_sub(self.start)) as u64;
            ((ticks as u128 * 1_000_000_000u128) / (self.freq as u128)) as u64
        }
    }

    #[inline]
    pub fn signal_stop_event() {
        let h = STOP_EVENT.load(Ordering::Acquire);
        if h != 0 {
            unsafe {
                let _ = SetEvent(h);
            }
        }
    }

    pub struct ReactiveWaiter {
        event_handle: isize,
        timer_handle: isize,
        armed_period_ms: Cell<u32>,
    }

    impl ReactiveWaiter {
        pub fn new() -> Self {
            let h = unsafe { CreateEventW(core::ptr::null(), 1, 0, core::ptr::null()) };
            if h != 0 {
                STOP_EVENT.store(h, Ordering::Release);
                if !is_running() {
                    unsafe {
                        let _ = SetEvent(h);
                    }
                }
            }
            let mut timer = unsafe {
                CreateWaitableTimerExW(
                    core::ptr::null(),
                    core::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            if timer == 0 {
                timer = unsafe {
                    CreateWaitableTimerExW(core::ptr::null(), core::ptr::null(), 0, TIMER_ALL_ACCESS)
                };
            }
            Self {
                event_handle: h,
                timer_handle: timer,
                armed_period_ms: Cell::new(0),
            }
        }

        #[inline]
        pub fn wait_stop_or_timeout_ms(&self, timeout_ms: u32) {
            if self.event_handle != 0 && is_running() {
                unsafe {
                    let _ = WaitForSingleObject(self.event_handle, timeout_ms);
                }
            }
        }

        #[inline]
        pub fn disarm_idle_timer(&self) {
            if self.timer_handle != 0 && self.armed_period_ms.get() != 0 {
                unsafe {
                    let _ = CancelWaitableTimer(self.timer_handle);
                }
                self.armed_period_ms.set(0);
            }
        }

        #[inline]
        pub fn wait_idle_tick(&self, watch_handle: Option<isize>, period_ms: u32) -> WaitOutcome {
            if !is_running() {
                return WaitOutcome::Stop;
            }
            let period_ms = period_ms.max(1);
            if self.timer_handle == 0 || self.event_handle == 0 {
                self.wait_stop_or_timeout_ms(period_ms);
                if !is_running() {
                    return WaitOutcome::Stop;
                }
                if let Some(wh) = watch_handle {
                    if wh != 0 && unsafe { WaitForSingleObject(wh, 0) } == WAIT_OBJECT_0 {
                        return WaitOutcome::ServerExited;
                    }
                }
                return WaitOutcome::Tick;
            }

            if self.armed_period_ms.get() != period_ms {
                let due: i64 = -(period_ms as i64) * 10_000;
                let ok = unsafe {
                    SetWaitableTimer(
                        self.timer_handle,
                        &due,
                        period_ms as i32,
                        core::ptr::null(),
                        core::ptr::null(),
                        0,
                    )
                };
                if ok != 0 {
                    self.armed_period_ms.set(period_ms);
                }
            }

            let mut handles = [self.event_handle, self.timer_handle, 0isize];
            let count = if let Some(wh) = watch_handle {
                if wh != 0 {
                    handles[2] = wh;
                    3u32
                } else {
                    2u32
                }
            } else {
                2u32
            };

            let res = unsafe { WaitForMultipleObjects(count, handles.as_ptr(), 0, INFINITE) };
            match res {
                r if r == WAIT_OBJECT_0 => WaitOutcome::Stop,
                r if r == WAIT_OBJECT_0 + 1 => WaitOutcome::Tick,
                r if count == 3 && r == WAIT_OBJECT_0 + 2 => WaitOutcome::ServerExited,
                _ => {
                    if is_running() {
                        WaitOutcome::Tick
                    } else {
                        WaitOutcome::Stop
                    }
                }
            }
        }
    }

    impl Drop for ReactiveWaiter {
        fn drop(&mut self) {
            self.disarm_idle_timer();
            if self.timer_handle != 0 {
                unsafe {
                    let _ = CloseHandle(self.timer_handle);
                }
            }
            if self.event_handle != 0 {
                let _ = STOP_EVENT.compare_exchange(
                    self.event_handle,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                unsafe {
                    let _ = CloseHandle(self.event_handle);
                }
            }
        }
    }

    pub struct MappedReadOnlyShm {
        map_handle: isize,
        view: *const u8,
        len: usize,
    }

    impl MappedReadOnlyShm {
        pub fn open_utf8(name_nul: &[u8], min_len: usize) -> Option<Self> {
            let mut wide = [0u16; 260];
            utf8_nul_to_utf16(name_nul, &mut wide)?;
            let map_handle = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, wide.as_ptr()) };
            if map_handle == 0 {
                return None;
            }
            // Map the full section (size = 0) and inspect the committed region size via VirtualQuery.
            let view = unsafe { MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0) } as *const u8;
            if view.is_null() {
                unsafe {
                    let _ = CloseHandle(map_handle);
                }
                return None;
            }
            let mut mbi = MemoryBasicInformation::default();
            let queried = unsafe {
                VirtualQuery(
                    view.cast(),
                    &mut mbi,
                    core::mem::size_of::<MemoryBasicInformation>(),
                )
            };
            if queried < core::mem::size_of::<MemoryBasicInformation>()
                || mbi.region_size < min_len
                || ((view as usize) & 7) != 0
            {
                unsafe {
                    let _ = UnmapViewOfFile(view.cast());
                    let _ = CloseHandle(map_handle);
                }
                return None;
            }
            Some(Self {
                map_handle,
                view,
                len: mbi.region_size,
            })
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn read_volatile_u8(&self, byte_offset: usize) -> Option<u8> {
            if byte_offset >= self.len {
                return None;
            }
            let ptr = unsafe { self.view.add(byte_offset) };
            Some(unsafe { core::ptr::read_volatile(ptr) })
        }

        #[inline]
        pub fn read_volatile_u32(&self, byte_offset: usize) -> Option<u32> {
            if (byte_offset & 3) != 0 || byte_offset.checked_add(4)? > self.len {
                return None;
            }
            let ptr = unsafe { self.view.add(byte_offset) } as *const u32;
            Some(unsafe { core::ptr::read_volatile(ptr) })
        }

        #[inline]
        pub fn read_volatile_u64(&self, byte_offset: usize) -> Option<u64> {
            if (byte_offset & 7) != 0 || byte_offset.checked_add(8)? > self.len {
                return None;
            }
            let ptr = unsafe { self.view.add(byte_offset) } as *const u64;
            Some(unsafe { core::ptr::read_volatile(ptr) })
        }

        #[inline]
        pub fn copy_volatile_u32_words(&self, byte_offset: usize, dst: &mut [u32]) -> bool {
            if (byte_offset & 3) != 0 {
                return false;
            }
            let Some(byte_len) = dst.len().checked_mul(4) else {
                return false;
            };
            let Some(end) = byte_offset.checked_add(byte_len) else {
                return false;
            };
            if end > self.len {
                return false;
            }
            let src_ptr = unsafe { self.view.add(byte_offset) } as *const u32;
            let mut i = 0usize;
            while i < dst.len() {
                dst[i] = unsafe { core::ptr::read_volatile(src_ptr.add(i)) };
                i += 1;
            }
            true
        }
    }

    impl Drop for MappedReadOnlyShm {
        fn drop(&mut self) {
            if !self.view.is_null() {
                unsafe {
                    let _ = UnmapViewOfFile(self.view.cast());
                }
            }
            if self.map_handle != 0 {
                unsafe {
                    let _ = CloseHandle(self.map_handle);
                }
            }
        }
    }

    pub struct ProcessWaitHandle {
        handle: isize,
    }

    impl ProcessWaitHandle {
        pub fn open_sync(pid: u32) -> Option<Self> {
            let h = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
            if h != 0 {
                Some(Self { handle: h })
            } else {
                None
            }
        }

        #[inline]
        pub fn raw(&self) -> isize {
            self.handle
        }
    }

    impl Drop for ProcessWaitHandle {
        fn drop(&mut self) {
            if self.handle != 0 {
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
            }
        }
    }

    fn utf16_eq_ascii_ignore_case(wide: &[u16], ascii: &[u8]) -> bool {
        let mut len = 0usize;
        while len < wide.len() && wide[len] != 0 {
            len += 1;
        }
        if len != ascii.len() {
            return false;
        }
        let mut i = 0;
        while i < len {
            let w = wide[i];
            if w > 0x7F {
                return false;
            }
            let a = (w as u8).to_ascii_lowercase();
            let b = ascii[i].to_ascii_lowercase();
            if a != b {
                return false;
            }
            i += 1;
        }
        true
    }

    pub fn find_connected_vrserver_shm(
    ) -> Option<(u32, Option<ProcessWaitHandle>, MappedReadOnlyShm, MappedReadOnlyShm)> {
        let self_pid = unsafe { GetCurrentProcessId() };
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snap == INVALID_HANDLE_VALUE || snap == 0 {
            return None;
        }

        let mut entry = ProcessEntry32W::default();
        let mut found = None;
        let mut has_item = unsafe { Process32FirstW(snap, &mut entry) != 0 };
        while has_item {
            if utf16_eq_ascii_ignore_case(&entry.sz_exe_file, b"vrserver.exe") {
                let server_pid = entry.th32_process_id;
                let mut conn_name = StackBuf::<128>::new();
                let _ = write!(
                    conn_name,
                    "VR_InputConnectionState_{}_{}-IPCWrapper\0",
                    self_pid, server_pid
                );
                let mut state_name = StackBuf::<128>::new();
                let _ = write!(state_name, "VR_InputState_{}-IPCWrapper\0", server_pid);

                if let (Some(conn_shm), Some(state_shm)) = (
                    MappedReadOnlyShm::open_utf8(conn_name.as_bytes(), 64),
                    MappedReadOnlyShm::open_utf8(state_name.as_bytes(), 64),
                ) {
                    let wait_handle = ProcessWaitHandle::open_sync(server_pid);
                    found = Some((server_pid, wait_handle, state_shm, conn_shm));
                    break;
                }
            }
            entry.dw_size = core::mem::size_of::<ProcessEntry32W>() as u32;
            has_item = unsafe { Process32NextW(snap, &mut entry) != 0 };
        }

        unsafe {
            let _ = CloseHandle(snap);
        }
        found
    }

    pub fn open_property_container_shm(
        server_pid: u32,
        container_id: u64,
    ) -> Option<(MappedReadOnlyShm, MappedReadOnlyShm, MappedReadOnlyShm)> {
        let mut hdr_name = StackBuf::<128>::new();
        let _ = write!(
            hdr_name,
            "PC_{:x}_header_{}-IPCWrapper\0",
            container_id, server_pid
        );
        let hdr_shm = MappedReadOnlyShm::open_utf8(hdr_name.as_bytes(), 16)?;

        let mut tbl_name = StackBuf::<128>::new();
        let _ = write!(
            tbl_name,
            "PC_{:x}_table0_{}-IPCWrapper\0",
            container_id, server_pid
        );
        let tbl_shm = MappedReadOnlyShm::open_utf8(tbl_name.as_bytes(), 16)?;

        let mut sto_name = StackBuf::<128>::new();
        let _ = write!(
            sto_name,
            "PC_{:x}_storage0_{}-IPCWrapper\0",
            container_id, server_pid
        );
        let sto_shm = MappedReadOnlyShm::open_utf8(sto_name.as_bytes(), 16)?;
        Some((hdr_shm, tbl_shm, sto_shm))
    }

    pub struct DynamicLibrary {
        handle: isize,
    }

    impl DynamicLibrary {
        pub fn open_utf8(path_nul: &[u8]) -> Option<Self> {
            let mut wide = [0u16; 520];
            let len = utf8_nul_to_utf16(path_nul, &mut wide)?;
            if len == 0 {
                return None;
            }
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            if handle != 0 {
                Some(Self { handle })
            } else {
                None
            }
        }

        /// # Safety
        /// `symbol_nul` must be a valid NUL-terminated ASCII symbol name.
        pub unsafe fn get_symbol(&self, symbol_nul: &[u8]) -> Option<*const c_void> {
            if symbol_nul.last() != Some(&0) {
                return None;
            }
            let ptr = unsafe { GetProcAddress(self.handle, symbol_nul.as_ptr()) };
            if ptr.is_null() { None } else { Some(ptr) }
        }
    }

    impl Drop for DynamicLibrary {
        fn drop(&mut self) {
            if self.handle != 0 {
                unsafe {
                    let _ = FreeLibrary(self.handle);
                }
            }
        }
    }

    pub fn is_vrserver_running() -> bool {
        let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snap == INVALID_HANDLE_VALUE || snap == 0 {
            return false;
        }
        let mut entry = ProcessEntry32W::default();
        let mut found = false;
        let mut has_item = unsafe { Process32FirstW(snap, &mut entry) != 0 };
        while has_item {
            if utf16_eq_ascii_ignore_case(&entry.sz_exe_file, b"vrserver.exe") {
                found = true;
                break;
            }
            entry.dw_size = core::mem::size_of::<ProcessEntry32W>() as u32;
            has_item = unsafe { Process32NextW(snap, &mut entry) != 0 };
        }
        unsafe {
            let _ = CloseHandle(snap);
        }
        found
    }

    pub fn with_scratch_buffer<F: FnOnce(&mut [u8])>(size: usize, f: F) {
        if size == 0 {
            return;
        }
        unsafe {
            let ptr = VirtualAlloc(
                core::ptr::null_mut(),
                size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            );
            if ptr.is_null() {
                return;
            }
            let slice = core::slice::from_raw_parts_mut(ptr, size);
            f(slice);
            let _ = VirtualFree(ptr.cast(), 0, MEM_RELEASE);
        }
    }

    pub fn ensure_dir(path: &[u8]) -> bool {
        let mut wide = [0u16; 520];
        if utf8_nul_to_utf16(path, &mut wide).is_none() {
            return false;
        }
        unsafe {
            if CreateDirectoryW(wide.as_ptr(), core::ptr::null()) != 0 {
                return true;
            }
            let attrs = GetFileAttributesW(wide.as_ptr());
            attrs != INVALID_FILE_ATTRIBUTES
        }
    }

    pub fn read_file_exact_checked(path: &[u8], out: &mut [u8]) -> Option<usize> {
        let mut wide = [0u16; 520];
        utf8_nul_to_utf16(path, &mut wide)?;
        unsafe {
            let h = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                core::ptr::null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                0,
            );
            if h == INVALID_HANDLE_VALUE || h == 0 {
                let err = GetLastError();
                if err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND {
                    return Some(0);
                }
                return None;
            }
            let mut file_size = 0i64;
            if GetFileSizeEx(h, &mut file_size) == 0 || file_size < 0 {
                let _ = CloseHandle(h);
                return None;
            }
            if (file_size as usize) > out.len() {
                let _ = CloseHandle(h);
                return None;
            }
            let expected = file_size as u32;
            let mut read_bytes = 0u32;
            let ok = ReadFile(
                h,
                out.as_mut_ptr(),
                expected,
                &mut read_bytes,
                core::ptr::null_mut(),
            );
            let _ = CloseHandle(h);
            if ok != 0 && read_bytes == expected {
                Some(read_bytes as usize)
            } else {
                None
            }
        }
    }

    pub fn write_file_atomic(path: &[u8], data: &[u8]) -> bool {
        let mut tmp_path = StackBuf::<528>::new();
        if !tmp_path.push_bytes(path) || !tmp_path.push_bytes(b".tmp") {
            return false;
        }
        let mut wpath = [0u16; 520];
        let mut wtmp = [0u16; 528];
        if utf8_nul_to_utf16(path, &mut wpath).is_none()
            || utf8_nul_to_utf16(tmp_path.as_bytes(), &mut wtmp).is_none()
        {
            return false;
        }
        unsafe {
            let h = CreateFileW(
                wtmp.as_ptr(),
                GENERIC_WRITE,
                0,
                core::ptr::null(),
                CREATE_ALWAYS,
                FILE_ATTRIBUTE_NORMAL,
                0,
            );
            if h == INVALID_HANDLE_VALUE || h == 0 {
                return false;
            }
            let mut written = 0u32;
            let ok = WriteFile(
                h,
                data.as_ptr(),
                data.len() as u32,
                &mut written,
                core::ptr::null_mut(),
            );
            let flushed = FlushFileBuffers(h) != 0;
            let _ = CloseHandle(h);
            if ok == 0 || (written as usize) != data.len() || !flushed {
                let _ = DeleteFileW(wtmp.as_ptr());
                return false;
            }
            if MoveFileExW(
                wtmp.as_ptr(),
                wpath.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            ) != 0
            {
                true
            } else {
                let _ = DeleteFileW(wtmp.as_ptr());
                false
            }
        }
    }

    pub(super) fn read_vrpath_file(out: &mut [u8]) -> Option<usize> {
        let env_name: [u16; 13] = [
            b'L' as u16, b'O' as u16, b'C' as u16, b'A' as u16, b'L' as u16, b'A' as u16,
            b'P' as u16, b'P' as u16, b'D' as u16, b'A' as u16, b'T' as u16, b'A' as u16, 0,
        ];
        let mut local_app_data = [0u16; 520];
        let n = unsafe {
            GetEnvironmentVariableW(
                env_name.as_ptr(),
                local_app_data.as_mut_ptr(),
                local_app_data.len() as u32,
            )
        };
        if n == 0 || (n as usize) >= local_app_data.len() {
            return None;
        }
        let mut vrpath_utf8 = StackBuf::<520>::new();
        if !push_utf16_as_utf8(&local_app_data[..n as usize], &mut vrpath_utf8) {
            return None;
        }
        let _ = vrpath_utf8.push_bytes(b"\\openvr\\openvrpaths.vrpath\0");
        let mut wide = [0u16; 520];
        utf8_nul_to_utf16(vrpath_utf8.as_bytes(), &mut wide)?;
        read_file_head(&wide, out)
    }

    pub fn load_openvr_library() -> Option<DynamicLibrary> {
        if let Some(lib) = DynamicLibrary::open_utf8(b"openvr_api.dll\0") {
            return Some(lib);
        }

        // Try alongside the executable.
        if let Some(exe_dir) = exe_dir_utf8() {
            let mut buf = StackBuf::<520>::new();
            let _ = buf.push_bytes(exe_dir.as_bytes());
            let _ = buf.push_bytes(b"\\openvr_api.dll\0");
            if let Some(lib) = DynamicLibrary::open_utf8(buf.as_bytes()) {
                return Some(lib);
            }
        }

        // Read %LOCALAPPDATA%\openvr\openvrpaths.vrpath to locate SteamVR's runtime DLL.
        let mut file_buf = [0u8; 4096];
        if let Some(read_len) = read_vrpath_file(&mut file_buf) {
            let mut runtime_buf = [0u8; 512];
            if let Some(rt) = parse_vrpath_runtime(&file_buf[..read_len], &mut runtime_buf) {
                let mut dll_path = StackBuf::<600>::new();
                let _ = dll_path.push_bytes(rt);
                let _ = dll_path.push_bytes(b"\\bin\\win64\\openvr_api.dll\0");
                if let Some(lib) = DynamicLibrary::open_utf8(dll_path.as_bytes()) {
                    return Some(lib);
                }
            }
        }
        None
    }

    pub fn query_chaperone_free_bytes() -> Option<u64> {
        let mut file_buf = [0u8; 4096];
        let read_len = read_vrpath_file(&mut file_buf)?;
        let mut cfg_buf = [0u8; 512];
        let cfg = parse_vrpath_config(&file_buf[..read_len], &mut cfg_buf)?;
        let mut dir_path = StackBuf::<520>::new();
        if !dir_path.push_bytes(cfg) || !dir_path.push_cstr_end() {
            return None;
        }
        let mut wide = [0u16; 520];
        utf8_nul_to_utf16(dir_path.as_bytes(), &mut wide)?;
        let mut free_avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, &mut total_free)
        };
        if ok != 0 { Some(free_avail) } else { None }
    }

    pub fn get_chaperone_file_path(out: &mut StackBuf<600>) -> bool {
        let mut file_buf = [0u8; 4096];
        let Some(read_len) = read_vrpath_file(&mut file_buf) else {
            return false;
        };
        let mut cfg_buf = [0u8; 512];
        let Some(cfg) = parse_vrpath_config(&file_buf[..read_len], &mut cfg_buf) else {
            return false;
        };
        out.clear();
        out.push_bytes(cfg) && out.push_bytes(b"\\chaperone_info.vrchap")
    }

    pub fn query_chaperone_file_stamp() -> Option<(u64, u64)> {
        let mut chap_path = StackBuf::<600>::new();
        if !get_chaperone_file_path(&mut chap_path) || !chap_path.push_cstr_end() {
            return None;
        }
        let mut wide = [0u16; 600];
        utf8_nul_to_utf16(chap_path.as_bytes(), &mut wide)?;
        let mut attr = Win32FileAttributeData::default();
        let ok = unsafe { GetFileAttributesExW(wide.as_ptr(), 0, &mut attr) };
        if ok == 0 {
            return None;
        }
        let size = ((attr.file_size_high as u64) << 32) | (attr.file_size_low as u64);
        Some((attr.last_write_time.to_ns(), size))
    }

    fn resolve_manifest_file(file_name: &[u8], out: &mut StackBuf<520>) -> bool {
        let mut check = |base: &[u8], sub: &[u8]| -> bool {
            out.clear();
            let ok = out.push_bytes(base)
                && out.push_bytes(sub)
                && out.push_bytes(file_name)
                && out.push_cstr_end();
            ok && path_exists_utf8_nul(out.as_bytes())
        };

        if let Some(exe_dir) = exe_dir_utf8() {
            let exe_bytes = exe_dir.as_bytes();
            if check(exe_bytes, b"\\manifest\\") {
                return true;
            }
            let p1 = pop_path_component(exe_bytes);
            let p2 = pop_path_component(p1);
            if !p2.is_empty() && check(p2, b"\\manifest\\") {
                return true;
            }
            if check(exe_bytes, b"\\") {
                return true;
            }
        }

        if let Some(cwd) = cwd_utf8() {
            let cwd_bytes = cwd.as_bytes();
            if check(cwd_bytes, b"\\manifest\\") || check(cwd_bytes, b"\\") {
                return true;
            }
        }

        false
    }

    #[inline]
    pub fn resolve_action_manifest_path(out: &mut StackBuf<520>) -> bool {
        resolve_manifest_file(b"actions.json", out)
    }

    #[inline]
    pub fn resolve_vrmanifest_path(out: &mut StackBuf<520>) -> bool {
        resolve_manifest_file(b"nexashift.vrmanifest", out)
    }

    pub fn query_process_stats() -> ProcessStats {
        let mut stats = ProcessStats::default();
        unsafe {
            let proc_handle = GetCurrentProcess();
            let mut create = FileTime::default();
            let mut exit = FileTime::default();
            let mut kernel = FileTime::default();
            let mut user = FileTime::default();
            if GetProcessTimes(proc_handle, &mut create, &mut exit, &mut kernel, &mut user) != 0 {
                stats.cpu_time_ns = kernel.to_ns().saturating_add(user.to_ns());
            }

            let mut cycles = 0u64;
            if QueryThreadCycleTime(GetCurrentThread(), &mut cycles) != 0 {
                stats.cpu_cycles = cycles;
            }

            let mut mem = ProcessMemoryCountersEx::default();
            mem.cb = core::mem::size_of::<ProcessMemoryCountersEx>() as u32;
            if K32GetProcessMemoryInfo(proc_handle, &mut mem, mem.cb) != 0 {
                stats.private_bytes = mem.private_usage as u64;
            }

            let mut io = IoCounters::default();
            if GetProcessIoCounters(proc_handle, &mut io) != 0 {
                stats.write_bytes = io.write_transfer_count;
                stats.write_ops = io.write_operation_count;
            }
        }
        stats
    }

    pub fn command_line_has_flag(flag: &[u8]) -> bool {
        let ptr = unsafe { GetCommandLineW() };
        if ptr.is_null() {
            return false;
        }
        let mut len = 0usize;
        unsafe {
            while len < 1024 && *ptr.add(len) != 0 {
                len += 1;
            }
        }
        let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
        let mut i = 0usize;
        while i < slice.len() {
            // Skip whitespace.
            while i < slice.len() && (slice[i] == b' ' as u16 || slice[i] == b'\t' as u16) {
                i += 1;
            }
            if i >= slice.len() {
                break;
            }
            let token_start;
            let token_end;
            if slice[i] == b'"' as u16 {
                i += 1;
                token_start = i;
                while i < slice.len() && slice[i] != b'"' as u16 {
                    i += 1;
                }
                token_end = i;
                if i < slice.len() {
                    i += 1;
                }
            } else {
                token_start = i;
                while i < slice.len() && slice[i] != b' ' as u16 && slice[i] != b'\t' as u16 {
                    i += 1;
                }
                token_end = i;
            }
            let tok = &slice[token_start..token_end];
            if tok.len() == flag.len() {
                let mut eq = true;
                let mut k = 0;
                while k < tok.len() {
                    if tok[k] != flag[k] as u16 {
                        eq = false;
                        break;
                    }
                    k += 1;
                }
                if eq {
                    return true;
                }
            }
        }
        false
    }

    fn path_exists_utf8_nul(path_nul: &[u8]) -> bool {
        let mut wide = [0u16; 520];
        let Some(_) = utf8_nul_to_utf16(path_nul, &mut wide) else {
            return false;
        };
        let attrs = unsafe { GetFileAttributesW(wide.as_ptr()) };
        attrs != INVALID_FILE_ATTRIBUTES
    }

    fn exe_dir_utf8() -> Option<StackBuf<520>> {
        let mut wide = [0u16; 520];
        let n = unsafe { GetModuleFileNameW(0, wide.as_mut_ptr(), wide.len() as u32) };
        if n == 0 || (n as usize) >= wide.len() {
            return None;
        }
        let mut utf8 = StackBuf::<520>::new();
        if !push_utf16_as_utf8(&wide[..n as usize], &mut utf8) {
            return None;
        }
        let dir_len = pop_path_component(utf8.as_bytes()).len();
        utf8.len = dir_len;
        Some(utf8)
    }

    fn cwd_utf8() -> Option<StackBuf<520>> {
        let mut wide = [0u16; 520];
        let n = unsafe { GetCurrentDirectoryW(wide.len() as u32, wide.as_mut_ptr()) };
        if n == 0 || (n as usize) >= wide.len() {
            return None;
        }
        let mut utf8 = StackBuf::<520>::new();
        if !push_utf16_as_utf8(&wide[..n as usize], &mut utf8) {
            return None;
        }
        Some(utf8)
    }

    fn read_file_head(path_wide_nul: &[u16], out: &mut [u8]) -> Option<usize> {
        let h = unsafe {
            CreateFileW(
                path_wide_nul.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                core::ptr::null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                0,
            )
        };
        if h == INVALID_HANDLE_VALUE || h == 0 {
            return None;
        }
        let mut read = 0u32;
        let ok = unsafe {
            ReadFile(
                h,
                out.as_mut_ptr(),
                out.len() as u32,
                &mut read,
                core::ptr::null_mut(),
            )
        };
        unsafe {
            let _ = CloseHandle(h);
        }
        if ok != 0 { Some(read as usize) } else { None }
    }

    fn push_utf16_as_utf8<const N: usize>(src: &[u16], dst: &mut StackBuf<N>) -> bool {
        let mut i = 0;
        while i < src.len() {
            let unit = src[i];
            let cp = if (0xD800..=0xDBFF).contains(&unit) && i + 1 < src.len() {
                let low = src[i + 1];
                if (0xDC00..=0xDFFF).contains(&low) {
                    i += 1;
                    0x10000 + (((unit as u32 - 0xD800) << 10) | (low as u32 - 0xDC00))
                } else {
                    0xFFFD
                }
            } else {
                unit as u32
            };
            let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
            let mut tmp = [0u8; 4];
            let encoded = ch.encode_utf8(&mut tmp);
            if !dst.push_bytes(encoded.as_bytes()) {
                return false;
            }
            i += 1;
        }
        true
    }

    fn utf8_nul_to_utf16(src_nul: &[u8], dst: &mut [u16]) -> Option<usize> {
        let end = src_nul.iter().position(|&b| b == 0).unwrap_or(src_nul.len());
        let s = core::str::from_utf8(&src_nul[..end]).ok()?;
        let mut pos = 0usize;
        for ch in s.chars() {
            let mut pair = [0u16; 2];
            let enc = ch.encode_utf16(&mut pair);
            if pos + enc.len() >= dst.len() {
                return None;
            }
            for u in enc.iter() {
                dst[pos] = *u;
                pos += 1;
            }
        }
        if pos >= dst.len() {
            return None;
        }
        dst[pos] = 0;
        Some(pos)
    }
}

// ============================================================================
// Linux implementation
// ============================================================================
#[cfg(target_os = "linux")]
mod imp {
    use super::*;

    use core::sync::atomic::AtomicI32;

    const CLOCK_MONOTONIC: i32 = 1;
    const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
    const RTLD_NOW: i32 = 2;
    const F_OK: i32 = 0;
    const O_RDONLY: i32 = 0;
    const O_WRONLY: i32 = 1;
    const O_CREAT: i32 = 0o100;
    const O_TRUNC: i32 = 0o1000;
    const O_NONBLOCK_CLOEXEC: i32 = 0x0008_0800;
    const ENOENT: i32 = 2;
    const SEEK_SET: i32 = 0;
    const SEEK_END: i32 = 2;
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const POLLIN: i16 = 1;
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;

    static STOP_PIPE_WR: AtomicI32 = AtomicI32::new(-1);

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct StatVfs {
        f_bsize: usize,
        f_frsize: usize,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: usize,
        f_flag: usize,
        f_namemax: usize,
        __f_spare: [i32; 6],
    }

    #[link(name = "c")]
    unsafe extern "C" {
        fn statvfs(path: *const u8, buf: *mut StatVfs) -> i32;
        fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
        fn _exit(status: i32) -> !;
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
        fn pipe2(pipefd: *mut i32, flags: i32) -> i32;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        fn readlink(pathname: *const u8, buf: *mut u8, bufsiz: usize) -> isize;
        fn getcwd(buf: *mut u8, size: usize) -> *mut u8;
        fn getenv(name: *const u8) -> *const u8;
        fn access(pathname: *const u8, mode: i32) -> i32;
        fn open(pathname: *const u8, flags: i32, ...) -> i32;
        fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
        fn lseek(fd: i32, offset: i64, whence: i32) -> i64;
        fn fsync(fd: i32) -> i32;
        fn close(fd: i32) -> i32;
        fn unlink(pathname: *const u8) -> i32;
        fn rename(oldpath: *const u8, newpath: *const u8) -> i32;
        fn mkdir(pathname: *const u8, mode: u32) -> i32;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
        fn __errno_location() -> *mut i32;
        fn signal(signum: i32, handler: usize) -> usize;
    }

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const u8) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    extern "C" fn posix_signal_handler(_sig: i32) {
        request_stop();
    }

    pub fn install_signal_handlers() {
        unsafe {
            let _ = signal(SIGINT, posix_signal_handler as *const () as usize);
            let _ = signal(SIGTERM, posix_signal_handler as *const () as usize);
        }
    }

    pub fn write_stdout(bytes: &[u8]) {
        unsafe {
            let _ = write(1, bytes.as_ptr().cast(), bytes.len());
        }
    }

    pub fn write_stderr(bytes: &[u8]) {
        unsafe {
            let _ = write(2, bytes.as_ptr().cast(), bytes.len());
        }
    }

    pub fn exit_process(code: u32) -> ! {
        unsafe { _exit(code as i32) }
    }

    pub fn abort() -> ! {
        exit_process(101)
    }

    pub struct MonotonicClock {
        start_ns: u64,
    }

    impl MonotonicClock {
        pub fn new() -> Self {
            Self {
                start_ns: raw_clock_ns(CLOCK_MONOTONIC),
            }
        }

        #[inline]
        pub fn now_ns(&self) -> u64 {
            raw_clock_ns(CLOCK_MONOTONIC).saturating_sub(self.start_ns)
        }
    }

    fn raw_clock_ns(clock_id: i32) -> u64 {
        let mut ts = Timespec::default();
        if unsafe { clock_gettime(clock_id, &mut ts) } != 0 {
            return 0;
        }
        (ts.tv_sec as u64)
            .saturating_mul(1_000_000_000)
            .saturating_add(ts.tv_nsec as u64)
    }

    #[inline]
    pub fn signal_stop_event() {
        let fd = STOP_PIPE_WR.load(Ordering::Acquire);
        if fd >= 0 {
            let b = 1u8;
            unsafe {
                let _ = write(fd, (&b as *const u8).cast(), 1);
            }
        }
    }

    pub struct ReactiveWaiter {
        read_fd: i32,
        write_fd: i32,
    }

    impl ReactiveWaiter {
        pub fn new() -> Self {
            let mut fds = [-1i32; 2];
            if unsafe { pipe2(fds.as_mut_ptr(), O_NONBLOCK_CLOEXEC) } == 0 {
                STOP_PIPE_WR.store(fds[1], Ordering::Release);
                if !is_running() {
                    signal_stop_event();
                }
                Self {
                    read_fd: fds[0],
                    write_fd: fds[1],
                }
            } else {
                Self {
                    read_fd: -1,
                    write_fd: -1,
                }
            }
        }

        #[inline]
        pub fn wait_stop_or_timeout_ms(&self, timeout_ms: u32) {
            if self.read_fd >= 0 && is_running() {
                let mut pfd = PollFd {
                    fd: self.read_fd,
                    events: POLLIN,
                    revents: 0,
                };
                unsafe {
                    let _ = poll(&mut pfd, 1, timeout_ms as i32);
                }
            }
        }

        #[inline]
        pub fn disarm_idle_timer(&self) {}

        #[inline]
        pub fn wait_idle_tick(&self, _watch_handle: Option<isize>, period_ms: u32) -> WaitOutcome {
            if !is_running() {
                return WaitOutcome::Stop;
            }
            if self.read_fd >= 0 {
                let mut pfd = PollFd {
                    fd: self.read_fd,
                    events: POLLIN,
                    revents: 0,
                };
                let ret = unsafe { poll(&mut pfd, 1, period_ms as i32) };
                if !is_running() || (ret > 0 && (pfd.revents & POLLIN) != 0) {
                    return WaitOutcome::Stop;
                }
            }
            WaitOutcome::Tick
        }
    }

    pub struct MappedReadOnlyShm;

    impl MappedReadOnlyShm {
        #[inline]
        pub fn len(&self) -> usize {
            0
        }

        #[inline]
        pub fn read_volatile_u8(&self, _byte_offset: usize) -> Option<u8> {
            None
        }

        #[inline]
        pub fn read_volatile_u32(&self, _byte_offset: usize) -> Option<u32> {
            None
        }

        #[inline]
        pub fn read_volatile_u64(&self, _byte_offset: usize) -> Option<u64> {
            None
        }

        #[inline]
        pub fn copy_volatile_u32_words(&self, _byte_offset: usize, _dst: &mut [u32]) -> bool {
            false
        }
    }

    pub struct ProcessWaitHandle;

    impl ProcessWaitHandle {
        #[inline]
        pub fn raw(&self) -> isize {
            0
        }
    }

    pub fn find_connected_vrserver_shm(
    ) -> Option<(u32, Option<ProcessWaitHandle>, MappedReadOnlyShm, MappedReadOnlyShm)> {
        None
    }

    pub fn open_property_container_shm(
        _server_pid: u32,
        _container_id: u64,
    ) -> Option<(MappedReadOnlyShm, MappedReadOnlyShm, MappedReadOnlyShm)> {
        None
    }

    impl Drop for ReactiveWaiter {
        fn drop(&mut self) {
            if self.write_fd >= 0 {
                let _ = STOP_PIPE_WR.compare_exchange(
                    self.write_fd,
                    -1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                unsafe {
                    let _ = close(self.write_fd);
                }
            }
            if self.read_fd >= 0 {
                unsafe {
                    let _ = close(self.read_fd);
                }
            }
        }
    }

    pub struct DynamicLibrary {
        handle: *mut c_void,
    }

    impl DynamicLibrary {
        pub fn open_utf8(path_nul: &[u8]) -> Option<Self> {
            if path_nul.last() != Some(&0) {
                return None;
            }
            let handle = unsafe { dlopen(path_nul.as_ptr(), RTLD_NOW) };
            if handle.is_null() {
                None
            } else {
                Some(Self { handle })
            }
        }

        /// # Safety
        /// `symbol_nul` must be a valid NUL-terminated ASCII symbol name.
        pub unsafe fn get_symbol(&self, symbol_nul: &[u8]) -> Option<*const c_void> {
            if symbol_nul.last() != Some(&0) {
                return None;
            }
            let ptr = unsafe { dlsym(self.handle, symbol_nul.as_ptr()) };
            if ptr.is_null() { None } else { Some(ptr) }
        }
    }

    impl Drop for DynamicLibrary {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    let _ = dlclose(self.handle);
                }
            }
        }
    }

    pub fn is_vrserver_running() -> bool {
        true
    }

    pub fn with_scratch_buffer<F: FnOnce(&mut [u8])>(size: usize, f: F) {
        if size == 0 {
            return;
        }
        unsafe {
            let ptr = mmap(
                core::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr.is_null() || ptr as isize == -1 {
                return;
            }
            let slice = core::slice::from_raw_parts_mut(ptr.cast::<u8>(), size);
            f(slice);
            let _ = munmap(ptr, size);
        }
    }

    fn path_to_cstr<const N: usize>(path: &[u8]) -> Option<StackBuf<N>> {
        let mut buf = StackBuf::<N>::new();
        if !buf.push_bytes(path) || !buf.push_cstr_end() {
            return None;
        }
        Some(buf)
    }

    pub fn ensure_dir(path: &[u8]) -> bool {
        let Some(cpath) = path_to_cstr::<520>(path) else {
            return false;
        };
        unsafe {
            if mkdir(cpath.as_bytes().as_ptr(), 0o755) == 0 {
                return true;
            }
            access(cpath.as_bytes().as_ptr(), F_OK) == 0
        }
    }

    pub fn read_file_exact_checked(path: &[u8], out: &mut [u8]) -> Option<usize> {
        let cpath = path_to_cstr::<520>(path)?;
        unsafe {
            let fd = open(cpath.as_bytes().as_ptr(), O_RDONLY, 0);
            if fd < 0 {
                if *__errno_location() == ENOENT {
                    return Some(0);
                }
                return None;
            }
            let file_size = lseek(fd, 0, SEEK_END);
            if file_size < 0 || (file_size as usize) > out.len() {
                let _ = close(fd);
                return None;
            }
            if lseek(fd, 0, SEEK_SET) < 0 {
                let _ = close(fd);
                return None;
            }
            let expected = file_size as usize;
            let mut total = 0usize;
            while total < expected {
                let n = read(
                    fd,
                    out[total..expected].as_mut_ptr().cast(),
                    expected - total,
                );
                if n <= 0 {
                    let _ = close(fd);
                    return None;
                }
                total += n as usize;
            }
            let _ = close(fd);
            Some(total)
        }
    }

    pub fn write_file_atomic(path: &[u8], data: &[u8]) -> bool {
        let Some(cpath) = path_to_cstr::<520>(path) else {
            return false;
        };
        let mut tmp = StackBuf::<528>::new();
        if !tmp.push_bytes(path) || !tmp.push_bytes(b".tmp") || !tmp.push_cstr_end() {
            return false;
        }
        unsafe {
            let fd = open(
                tmp.as_bytes().as_ptr(),
                O_WRONLY | O_CREAT | O_TRUNC,
                0o644,
            );
            if fd < 0 {
                return false;
            }
            let n = write(fd, data.as_ptr().cast(), data.len());
            let flushed = fsync(fd) == 0;
            let _ = close(fd);
            if n < 0 || (n as usize) != data.len() || !flushed {
                let _ = unlink(tmp.as_bytes().as_ptr());
                return false;
            }
            if rename(tmp.as_bytes().as_ptr(), cpath.as_bytes().as_ptr()) == 0 {
                true
            } else {
                let _ = unlink(tmp.as_bytes().as_ptr());
                false
            }
        }
    }

    pub(super) fn read_vrpath_file(out: &mut [u8]) -> Option<usize> {
        let mut vrpath = StackBuf::<520>::new();
        let xdg = unsafe { getenv(b"XDG_CONFIG_HOME\0".as_ptr()) };
        if !xdg.is_null() {
            let s = cstr_bytes(xdg);
            if !s.is_empty() {
                let _ = vrpath.push_bytes(s);
                let _ = vrpath.push_bytes(b"/openvr/openvrpaths.vrpath\0");
            }
        }
        if vrpath.len == 0 {
            let home = unsafe { getenv(b"HOME\0".as_ptr()) };
            if !home.is_null() {
                let s = cstr_bytes(home);
                if !s.is_empty() {
                    let _ = vrpath.push_bytes(s);
                    let _ = vrpath.push_bytes(b"/.config/openvr/openvrpaths.vrpath\0");
                }
            }
        }
        if vrpath.len == 0 {
            return None;
        }
        read_file_head(vrpath.as_bytes(), out)
    }

    pub fn load_openvr_library() -> Option<DynamicLibrary> {
        if let Some(lib) = DynamicLibrary::open_utf8(b"libopenvr_api.so\0") {
            return Some(lib);
        }

        if let Some(exe_dir) = exe_dir_utf8() {
            let mut buf = StackBuf::<520>::new();
            let _ = buf.push_bytes(exe_dir.as_bytes());
            let _ = buf.push_bytes(b"/libopenvr_api.so\0");
            if let Some(lib) = DynamicLibrary::open_utf8(buf.as_bytes()) {
                return Some(lib);
            }
        }

        let mut file_buf = [0u8; 4096];
        if let Some(read_len) = read_vrpath_file(&mut file_buf) {
            let mut runtime_buf = [0u8; 512];
            if let Some(rt) = parse_vrpath_runtime(&file_buf[..read_len], &mut runtime_buf) {
                let mut so_path = StackBuf::<600>::new();
                let _ = so_path.push_bytes(rt);
                let _ = so_path.push_bytes(b"/bin/linux64/libopenvr_api.so\0");
                if let Some(lib) = DynamicLibrary::open_utf8(so_path.as_bytes()) {
                    return Some(lib);
                }
            }
        }

        None
    }

    pub fn query_chaperone_free_bytes() -> Option<u64> {
        let mut file_buf = [0u8; 4096];
        let read_len = read_vrpath_file(&mut file_buf)?;
        let mut cfg_buf = [0u8; 512];
        let cfg = parse_vrpath_config(&file_buf[..read_len], &mut cfg_buf)?;
        let mut dir_path = StackBuf::<520>::new();
        if !dir_path.push_bytes(cfg) || !dir_path.push_cstr_end() {
            return None;
        }
        let mut st = StatVfs::default();
        if unsafe { statvfs(dir_path.as_bytes().as_ptr(), &mut st) } != 0 {
            return None;
        }
        Some(st.f_bavail.saturating_mul(st.f_frsize as u64))
    }

    pub fn get_chaperone_file_path(out: &mut StackBuf<600>) -> bool {
        let mut file_buf = [0u8; 4096];
        let Some(read_len) = read_vrpath_file(&mut file_buf) else {
            return false;
        };
        let mut cfg_buf = [0u8; 512];
        let Some(cfg) = parse_vrpath_config(&file_buf[..read_len], &mut cfg_buf) else {
            return false;
        };
        out.clear();
        out.push_bytes(cfg) && out.push_bytes(b"/chaperone_info.vrchap")
    }

    pub fn query_chaperone_file_stamp() -> Option<(u64, u64)> {
        let mut chap_path = StackBuf::<600>::new();
        if !get_chaperone_file_path(&mut chap_path) || !chap_path.push_cstr_end() {
            return None;
        }
        let fd = unsafe { open(chap_path.as_bytes().as_ptr(), O_RDONLY) };
        if fd < 0 {
            return None;
        }
        let size = unsafe { lseek(fd, 0, 2) };
        unsafe {
            let _ = close(fd);
        }
        if size >= 0 { Some((0, size as u64)) } else { None }
    }

    fn resolve_manifest_file(file_name: &[u8], out: &mut StackBuf<520>) -> bool {
        let mut check = |base: &[u8], sub: &[u8]| -> bool {
            out.clear();
            let ok = out.push_bytes(base)
                && out.push_bytes(sub)
                && out.push_bytes(file_name)
                && out.push_cstr_end();
            ok && path_exists_utf8_nul(out.as_bytes())
        };

        if let Some(exe_dir) = exe_dir_utf8() {
            let exe_bytes = exe_dir.as_bytes();
            if check(exe_bytes, b"/manifest/") {
                return true;
            }
            let p1 = pop_path_component(exe_bytes);
            let p2 = pop_path_component(p1);
            if !p2.is_empty() && check(p2, b"/manifest/") {
                return true;
            }
            if check(exe_bytes, b"/") {
                return true;
            }
        }

        if let Some(cwd) = cwd_utf8() {
            let cwd_bytes = cwd.as_bytes();
            if check(cwd_bytes, b"/manifest/") || check(cwd_bytes, b"/") {
                return true;
            }
        }

        false
    }

    #[inline]
    pub fn resolve_action_manifest_path(out: &mut StackBuf<520>) -> bool {
        resolve_manifest_file(b"actions.json", out)
    }

    #[inline]
    pub fn resolve_vrmanifest_path(out: &mut StackBuf<520>) -> bool {
        resolve_manifest_file(b"nexashift.vrmanifest", out)
    }

    pub fn query_process_stats() -> ProcessStats {
        let mut stats = ProcessStats::default();
        stats.cpu_time_ns = raw_clock_ns(CLOCK_PROCESS_CPUTIME_ID);

        let mut buf = [0u8; 2048];
        if let Some(n) = read_file_head(b"/proc/self/status\0", &mut buf) {
            if let Some(kb) = parse_proc_kv_u64(&buf[..n], b"VmRSS:") {
                stats.private_bytes = kb.saturating_mul(1024);
            }
        }
        if let Some(n) = read_file_head(b"/proc/self/io\0", &mut buf) {
            if let Some(wb) = parse_proc_kv_u64(&buf[..n], b"write_bytes:") {
                stats.write_bytes = wb;
            }
            if let Some(wo) = parse_proc_kv_u64(&buf[..n], b"syscr:") {
                let _ = wo;
            }
            if let Some(wo) = parse_proc_kv_u64(&buf[..n], b"syscw:") {
                stats.write_ops = wo;
            }
        }
        stats
    }

    pub fn command_line_has_flag(flag: &[u8]) -> bool {
        let mut buf = [0u8; 1024];
        let Some(n) = read_file_head(b"/proc/self/cmdline\0", &mut buf) else {
            return false;
        };
        let slice = &buf[..n];
        let mut start = 0usize;
        let mut i = 0usize;
        while i <= slice.len() {
            if i == slice.len() || slice[i] == 0 {
                if &slice[start..i] == flag {
                    return true;
                }
                start = i + 1;
            }
            i += 1;
        }
        false
    }

    fn parse_proc_kv_u64(buf: &[u8], key: &[u8]) -> Option<u64> {
        let pos = find_subslice(buf, key)?;
        let mut i = pos + key.len();
        while i < buf.len() && (buf[i] == b' ' || buf[i] == b'\t') {
            i += 1;
        }
        let mut val = 0u64;
        let mut any = false;
        while i < buf.len() && buf[i].is_ascii_digit() {
            any = true;
            val = val.saturating_mul(10).saturating_add((buf[i] - b'0') as u64);
            i += 1;
        }
        if any { Some(val) } else { None }
    }

    fn cstr_bytes<'a>(ptr: *const u8) -> &'a [u8] {
        let mut len = 0usize;
        unsafe {
            while len < 512 && *ptr.add(len) != 0 {
                len += 1;
            }
            core::slice::from_raw_parts(ptr, len)
        }
    }

    fn path_exists_utf8_nul(path_nul: &[u8]) -> bool {
        if path_nul.last() != Some(&0) {
            return false;
        }
        unsafe { access(path_nul.as_ptr(), F_OK) == 0 }
    }

    fn exe_dir_utf8() -> Option<StackBuf<520>> {
        let mut raw = [0u8; 512];
        let n = unsafe { readlink(b"/proc/self/exe\0".as_ptr(), raw.as_mut_ptr(), raw.len()) };
        if n <= 0 || (n as usize) >= raw.len() {
            return None;
        }
        let dir = pop_path_component(&raw[..n as usize]);
        let mut out = StackBuf::<520>::new();
        let _ = out.push_bytes(dir);
        Some(out)
    }

    fn cwd_utf8() -> Option<StackBuf<520>> {
        let mut raw = [0u8; 512];
        let ptr = unsafe { getcwd(raw.as_mut_ptr(), raw.len()) };
        if ptr.is_null() {
            return None;
        }
        let s = cstr_bytes(raw.as_ptr());
        let mut out = StackBuf::<520>::new();
        let _ = out.push_bytes(s);
        Some(out)
    }

    fn read_file_head(path_nul: &[u8], out: &mut [u8]) -> Option<usize> {
        if path_nul.last() != Some(&0) {
            return None;
        }
        let fd = unsafe { open(path_nul.as_ptr(), O_RDONLY) };
        if fd < 0 {
            return None;
        }
        let n = unsafe { read(fd, out.as_mut_ptr().cast(), out.len()) };
        unsafe {
            let _ = close(fd);
        }
        if n >= 0 { Some(n as usize) } else { None }
    }
}

pub const PATH_SEP: char = if cfg!(target_os = "windows") { '\\' } else { '/' };

pub const CHAPERONE_MAX_BYTES: usize = 262_144;
pub const MINIMAL_VALID_CHAPERONE_JSON: &[u8] =
    b"{\n   \"jsonid\" : \"chaperone_info\",\n   \"universes\" : [],\n   \"version\" : 5\n}\n";

/// Lightweight structural check so truncated or empty chaperone files never replace a valid backup.
pub fn is_plausible_chaperone_json(data: &[u8]) -> bool {
    let mut start = 0usize;
    while start < data.len() && matches!(data[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    let mut end = data.len();
    while end > start && matches!(data[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    let trimmed = &data[start..end];
    if trimmed.len() < 2 || trimmed[0] != b'{' || trimmed[trimmed.len() - 1] != b'}' {
        return false;
    }
    find_subslice(trimmed, b"\"chaperone_info\"").is_some()
        || find_subslice(trimmed, b"\"universes\"").is_some()
}

pub fn get_chaperone_backup_path(out: &mut StackBuf<620>) -> bool {
    let mut chap = StackBuf::<600>::new();
    if !imp::get_chaperone_file_path(&mut chap) {
        return false;
    }
    out.clear();
    out.push_bytes(chap.as_bytes()) && out.push_bytes(b".nexashift.bak")
}

/// Atomically snapshots the current `chaperone_info.vrchap` into `chaperone_info.vrchap.nexashift.bak`
/// only when it looks like valid chaperone JSON.
pub fn backup_chaperone_file() -> bool {
    let mut chap = StackBuf::<600>::new();
    let mut bak = StackBuf::<620>::new();
    if !imp::get_chaperone_file_path(&mut chap) || !get_chaperone_backup_path(&mut bak) {
        return false;
    }
    let mut ok = false;
    imp::with_scratch_buffer(CHAPERONE_MAX_BYTES, |buf| {
        if let Some(n) = imp::read_file_exact_checked(chap.as_bytes(), buf)
            && is_plausible_chaperone_json(&buf[..n])
        {
            ok = imp::write_file_atomic(bak.as_bytes(), &buf[..n]);
        }
    });
    ok
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChaperoneRepairOutcome {
    Healthy,
    RestoredFromBackup,
    ResetFromEmpty,
    Failed,
}

/// Checks `chaperone_info.vrchap` and automatically repairs it if it was truncated to 0 bytes
/// or corrupted: prefers a validated `.nexashift.bak` backup, and if no backup exists and the
/// file is literally 0 bytes, writes a minimal valid empty `chaperone_info` JSON object.
pub fn repair_chaperone_file_if_broken(min_free_bytes: u64) -> ChaperoneRepairOutcome {
    let mut chap = StackBuf::<600>::new();
    if !imp::get_chaperone_file_path(&mut chap) {
        return ChaperoneRepairOutcome::Failed;
    }
    let Some((_, size)) = imp::query_chaperone_file_stamp() else {
        return ChaperoneRepairOutcome::Failed;
    };

    let mut is_valid = false;
    if size > 0 {
        imp::with_scratch_buffer(CHAPERONE_MAX_BYTES, |buf| {
            if let Some(n) = imp::read_file_exact_checked(chap.as_bytes(), buf)
                && is_plausible_chaperone_json(&buf[..n])
            {
                is_valid = true;
            }
        });
        if is_valid {
            return ChaperoneRepairOutcome::Healthy;
        }
    }

    if let Some(free) = imp::query_chaperone_free_bytes()
        && free < min_free_bytes
    {
        return ChaperoneRepairOutcome::Failed;
    }

    let mut bak = StackBuf::<620>::new();
    if get_chaperone_backup_path(&mut bak) {
        let mut restored = false;
        imp::with_scratch_buffer(CHAPERONE_MAX_BYTES, |buf| {
            if let Some(n) = imp::read_file_exact_checked(bak.as_bytes(), buf)
                && n > 0
                && is_plausible_chaperone_json(&buf[..n])
            {
                restored = imp::write_file_atomic(chap.as_bytes(), &buf[..n]);
            }
        });
        if restored {
            return ChaperoneRepairOutcome::RestoredFromBackup;
        }
    }

    if size == 0 && imp::write_file_atomic(chap.as_bytes(), MINIMAL_VALID_CHAPERONE_JSON) {
        return ChaperoneRepairOutcome::ResetFromEmpty;
    }

    ChaperoneRepairOutcome::Failed
}

pub fn get_steamvr_config_dir(out: &mut StackBuf<520>) -> bool {
    let mut file_buf = [0u8; 4096];
    let Some(read_len) = imp::read_vrpath_file(&mut file_buf) else {
        return false;
    };
    let mut cfg_buf = [0u8; 512];
    let Some(cfg) = parse_vrpath_config(&file_buf[..read_len], &mut cfg_buf) else {
        return false;
    };
    out.clear();
    out.push_bytes(cfg)
}

pub use imp::{
    DynamicLibrary, MappedReadOnlyShm, MonotonicClock, ProcessWaitHandle, ReactiveWaiter, abort,
    command_line_has_flag, ensure_dir, exit_process, find_connected_vrserver_shm,
    get_chaperone_file_path, install_signal_handlers, is_vrserver_running, load_openvr_library,
    open_property_container_shm, query_chaperone_file_stamp, query_chaperone_free_bytes,
    query_process_stats, read_file_exact_checked, resolve_action_manifest_path,
    resolve_vrmanifest_path, with_scratch_buffer, write_file_atomic, write_stderr, write_stdout,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "windows")]
    #[test]
    fn windows_process_entry32w_size() {
        assert_eq!(core::mem::size_of::<imp::ProcessEntry32W>(), 568);
        assert_eq!(core::mem::size_of::<imp::MemoryBasicInformation>(), 48);
    }

    #[test]
    fn validates_plausible_chaperone_json() {
        assert!(is_plausible_chaperone_json(MINIMAL_VALID_CHAPERONE_JSON));
        assert!(is_plausible_chaperone_json(
            b"  { \"jsonid\": \"chaperone_info\", \"universes\": [] } \r\n"
        ));
        assert!(!is_plausible_chaperone_json(b""));
        assert!(!is_plausible_chaperone_json(b"{"));
        assert!(!is_plausible_chaperone_json(b"{ \"unrelated\": 1 }"));
        assert!(!is_plausible_chaperone_json(
            b"{ \"jsonid\": \"chaperone_info\", \"unterminated"
        ));
    }

    #[test]
    fn parses_vrpath_runtime_and_config_windows_and_linux() {
        let win_json = br#"{
            "config": ["E:\\Steam\\config"],
            "runtime": [
                "E:\\Program Files (x86)\\Steam\\steamapps\\common\\SteamVR"
            ],
            "version": 1
        }"#;
        let mut out = [0u8; 256];
        let cfg = parse_vrpath_config(win_json, &mut out).expect("should parse config");
        assert_eq!(cfg, b"E:\\Steam\\config");
        let rt = parse_vrpath_runtime(win_json, &mut out).expect("should parse runtime");
        assert_eq!(
            rt,
            b"E:\\Program Files (x86)\\Steam\\steamapps\\common\\SteamVR"
        );

        let lin_json = br#"{"config":["\/home\/user\/.steam\/config"],"runtime":["\/home\/user\/.local\/share\/Steam\/steamapps\/common\/SteamVR"]}"#;
        let cfg_lin = parse_vrpath_config(lin_json, &mut out).expect("should parse linux config");
        assert_eq!(cfg_lin, b"/home/user/.steam/config");
        let rt_lin = parse_vrpath_runtime(lin_json, &mut out).expect("should parse linux runtime");
        assert_eq!(
            rt_lin,
            b"/home/user/.local/share/Steam/steamapps/common/SteamVR"
        );
    }
}
