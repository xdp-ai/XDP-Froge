use std::fmt;
use std::io::Write;

pub fn emit(level: Option<&str>, message: fmt::Arguments<'_>) {
    emit_to(std::io::stdout(), level, message);
}

pub fn emit_stderr(message: fmt::Arguments<'_>) {
    emit_to(std::io::stderr(), Some("ERROR"), message);
}

pub fn emit_fragment(message: fmt::Arguments<'_>) {
    let mut stdout = std::io::stdout().lock();
    let prefix = "[XDP-SYSTEM] - ";
    let text = message.to_string();
    if text.is_empty() {
        let _ = write!(stdout, "{prefix}");
        return;
    }
    for fragment in text.split_inclusive('\n') {
        let _ = write!(stdout, "{prefix}{fragment}");
    }
}

pub fn emit_to(mut stream: impl Write, level: Option<&str>, message: fmt::Arguments<'_>) {
    let prefix = match level {
        Some("WARNING") => "[XDP-SYSTEM] - WARNING: ",
        Some("ERROR") => "[XDP-SYSTEM] - ERROR: ",
        _ => "[XDP-SYSTEM] - ",
    };
    let text = message.to_string();
    for line in text.lines() {
        let _ = writeln!(stream, "{prefix}{line}");
    }
    if text.is_empty() {
        let _ = writeln!(stream, "{prefix}");
    }
}

#[macro_export]
macro_rules! println {
    ($($arg:tt)*) => {
        $crate::emit(None, format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! eprintln {
    ($($arg:tt)*) => {
        $crate::emit_stderr(format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! warn {
    ($($arg:tt)*) => {
        $crate::emit_to(std::io::stderr(), Some("WARNING"), format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! error {
    ($($arg:tt)*) => {
        $crate::emit_to(std::io::stderr(), Some("ERROR"), format_args!($($arg)*))
    };
}

#[macro_export]
macro_rules! print {
    ($($arg:tt)*) => {
        $crate::emit_fragment(format_args!($($arg)*))
    };
}

#[cfg(test)]
mod tests {
    use super::emit_to;

    #[test]
    fn prefixes_multiline_warnings_and_errors() {
        let mut output = Vec::new();
        emit_to(&mut output, Some("WARNING"), format_args!("first\nsecond"));
        emit_to(&mut output, Some("ERROR"), format_args!("failed"));

        assert_eq!(
            String::from_utf8(output).unwrap(),
            "[XDP-SYSTEM] - WARNING: first\n\
             [XDP-SYSTEM] - WARNING: second\n\
             [XDP-SYSTEM] - ERROR: failed\n"
        );
    }
}
