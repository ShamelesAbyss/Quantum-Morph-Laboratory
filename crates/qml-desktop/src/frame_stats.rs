//! Bounded frame-timing statistics for the desktop UI.
//!
//! Two genuine measurements are kept in fixed-size ring buffers (no unbounded growth):
//! * **build time** — CPU time spent inside `App::update` building the UI for one frame;
//! * **interval** — wall time between consecutive `update` calls. egui repaints
//!   reactively, so idle periods lengthen intervals; the interval is only a frame-rate
//!   measure while something is animating.
//!
//! Percentiles are computed on demand from the retained window. Nothing is estimated.

use std::time::Duration;

/// Number of most recent frames retained.
pub const WINDOW: usize = 600;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Percentiles {
    pub samples: usize,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

#[derive(Debug, Default)]
struct Ring {
    buf: Vec<f32>,
    next: usize,
}

impl Ring {
    fn push(&mut self, ms: f32) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        if self.buf.len() < WINDOW {
            self.buf.push(ms);
        } else {
            self.buf[self.next] = ms;
        }
        self.next = (self.next + 1) % WINDOW;
    }

    fn percentiles(&self) -> Option<Percentiles> {
        if self.buf.is_empty() {
            return None;
        }
        let mut v = self.buf.clone();
        v.sort_by(f32::total_cmp);
        // Nearest-rank percentile on the sorted window.
        let rank = |p: f64| {
            let idx = ((p / 100.0) * v.len() as f64).ceil() as usize;
            f64::from(v[idx.clamp(1, v.len()) - 1])
        };
        Some(Percentiles {
            samples: v.len(),
            median_ms: rank(50.0),
            p95_ms: rank(95.0),
            p99_ms: rank(99.0),
            max_ms: f64::from(v[v.len() - 1]),
        })
    }
}

#[derive(Debug, Default)]
pub struct FrameStats {
    build: Ring,
    interval: Ring,
}

impl FrameStats {
    pub fn record_build(&mut self, d: Duration) {
        self.build.push(d.as_secs_f32() * 1000.0);
    }

    pub fn record_interval(&mut self, d: Duration) {
        self.interval.push(d.as_secs_f32() * 1000.0);
    }

    pub fn build(&self) -> Option<Percentiles> {
        self.build.percentiles()
    }

    pub fn interval(&self) -> Option<Percentiles> {
        self.interval.percentiles()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_has_no_statistics() {
        assert!(FrameStats::default().build().is_none());
    }

    #[test]
    fn nearest_rank_percentiles() {
        let mut s = FrameStats::default();
        for i in 1..=100 {
            s.record_build(Duration::from_micros(i * 1000));
        }
        let p = s.build().unwrap();
        assert_eq!(p.samples, 100);
        assert!((p.median_ms - 50.0).abs() < 1e-3);
        assert!((p.p95_ms - 95.0).abs() < 1e-3);
        assert!((p.p99_ms - 99.0).abs() < 1e-3);
        assert!((p.max_ms - 100.0).abs() < 1e-3);
    }

    #[test]
    fn window_is_bounded_and_keeps_latest() {
        let mut s = FrameStats::default();
        for _ in 0..WINDOW {
            s.record_interval(Duration::from_millis(100));
        }
        for _ in 0..WINDOW {
            s.record_interval(Duration::from_millis(5));
        }
        let p = s.interval().unwrap();
        assert_eq!(p.samples, WINDOW);
        assert!((p.max_ms - 5.0).abs() < 1e-3);
    }

    #[test]
    fn rejects_non_finite() {
        let mut s = FrameStats::default();
        s.build.push(f32::NAN);
        s.build.push(-1.0);
        assert!(s.build().is_none());
    }
}
