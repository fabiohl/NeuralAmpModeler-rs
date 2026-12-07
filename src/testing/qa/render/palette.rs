// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! ANSI palette, metric formatting, and qualitative threshold helpers for QA rendering.

use super::super::metrics::MetricValue;
use super::types::RenderStyle;

pub(super) struct Palette {
    green: &'static str,
    yellow: &'static str,
    red: &'static str,
    bold: &'static str,
    nc: &'static str,
}

impl Palette {
    pub(super) fn new(style: RenderStyle) -> Self {
        match style {
            RenderStyle::Ansi => Self {
                green: "\x1b[0;32m",
                yellow: "\x1b[1;33m",
                red: "\x1b[0;31m",
                bold: "\x1b[1m",
                nc: "\x1b[0m",
            },
            RenderStyle::Plain => Self {
                green: "",
                yellow: "",
                red: "",
                bold: "",
                nc: "",
            },
        }
    }

    fn paint(&self, color: &str, text: &str) -> String {
        format!("{color}{text}{}", self.nc)
    }

    pub(super) fn paint_class(&self, class: &str, text: &str) -> String {
        match class {
            "green" => self.green(text),
            "yellow" => self.yellow(text),
            "red" => self.red(text),
            _ => text.to_string(),
        }
    }

    pub(super) fn green(&self, text: &str) -> String {
        self.paint(self.green, text)
    }

    pub(super) fn yellow(&self, text: &str) -> String {
        self.paint(self.yellow, text)
    }

    pub(super) fn red(&self, text: &str) -> String {
        self.paint(self.red, text)
    }

    pub(super) fn bold(&self, text: &str) -> String {
        self.paint(self.bold, text)
    }
}

/// `printf "%.2e"` for small/scientific values, `%.4f` otherwise (mirror of
/// the bash `_fmt_metric`); `N/A` and non-finite literals pass through.
pub(super) fn fmt_metric(mv: &MetricValue) -> String {
    match mv {
        MetricValue::Na | MetricValue::Null => "N/A".to_string(),
        MetricValue::Raw(raw) => match raw.parse::<f64>() {
            Ok(v) if v.is_finite() => {
                if raw.contains(['e', 'E']) || (v != 0.0 && v.abs() < 0.0001) {
                    format!("{v:.2e}")
                } else {
                    format!("{v:.4}")
                }
            }
            _ => raw.clone(),
        },
    }
}

/// SNR is rendered with one decimal (mirror of the bash `_nfmt "%.1f"`).
pub(super) fn fmt_snr(mv: &MetricValue) -> String {
    match mv {
        MetricValue::Na | MetricValue::Null => "N/A".to_string(),
        MetricValue::Raw(raw) => match raw.parse::<f64>() {
            Ok(v) if v.is_finite() => format!("{v:.1}"),
            _ => raw.clone(),
        },
    }
}

/// Finite numeric value behind a metric, if any.
pub(super) fn metric_f64(mv: &MetricValue) -> Option<f64> {
    match mv {
        MetricValue::Na | MetricValue::Null => None,
        MetricValue::Raw(raw) => raw.parse::<f64>().ok().filter(|v| v.is_finite()),
    }
}

/// Visible width of a string, ignoring ANSI escape sequences.
fn visible_width(s: &str) -> usize {
    let mut width = 0;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            while let Some(&n) = chars.peek() {
                chars.next();
                if n == 'm' {
                    break;
                }
            }
        } else {
            width += 1;
        }
    }
    width
}

/// Left-pads `s` to `width` visible columns (ANSI-aware).
pub(super) fn pad(s: &str, width: usize) -> String {
    let visible = visible_width(s);
    if visible >= width {
        s.to_string()
    } else {
        format!("{s}{}", " ".repeat(width - visible))
    }
}

/// Truncates a label to `max` characters (the dashboard truncates to 38).
pub(super) fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max).collect()
    }
}

/// Strips the trailing ` @rate` and ` Live`/` HQ` decorations, mirroring the
/// bash `sed 's/ @.*//; s/ Live$//; s/ HQ$//'`.
pub(super) fn model_label(label: &str) -> String {
    let mut out = label.to_string();
    if let Some(pos) = out.find(" @") {
        out.truncate(pos);
    }
    for suffix in [" Live", " HQ"] {
        if let Some(stripped) = out.strip_suffix(suffix) {
            out = stripped.to_string();
        }
    }
    out
}

/// ESR color class: green < 1e-5, yellow < 1e-1, red otherwise.
pub(super) fn esr_color_class(esr: f64) -> &'static str {
    if esr < 1e-5 {
        "green"
    } else if esr < 1e-1 {
        "yellow"
    } else {
        "red"
    }
}

/// Short qualitative ESR verdict (English — the bash used PT here).
pub(super) fn esr_verdict_short(esr: f64) -> &'static str {
    if esr == 0.0 {
        "ZERO-ERROR"
    } else if esr < 1e-10 {
        "NOISE-FLOOR"
    } else if esr < 1e-5 {
        "IMPERCEPTIBLE"
    } else if esr < 1e-2 {
        "A/B SCIENTIFIC"
    } else if esr < 1e-1 {
        "AUDIBLE DIRECT"
    } else {
        "⚠ AUDIBLE"
    }
}

/// CPU budget percentage (RT deadline 1333 µs).
pub(super) fn budget_pct(latency_us: f64) -> f64 {
    (latency_us / 1333.0) * 100.0
}

/// CPU headroom percentage.
pub(super) fn budget_headroom(pct: f64) -> f64 {
    100.0 - pct
}

/// CPU budget color class by headroom (green > 50, yellow > 25, red otherwise).
pub(super) fn cpu_color_class(pct: f64) -> &'static str {
    let headroom = budget_headroom(pct);
    if headroom > 50.0 {
        "green"
    } else if headroom > 25.0 {
        "yellow"
    } else {
        "red"
    }
}
