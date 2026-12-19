//! Obsidian / Amethyst conversational palette for Q-Synapse (LUMINA v0.13.0).

use eframe::egui::{Color32, CornerRadius, Margin, Stroke};

pub const BG_PRIMARY: Color32 = Color32::from_rgb(13, 11, 20); // #0D0B14
pub const BG_SECONDARY: Color32 = Color32::from_rgb(20, 17, 30); // #14111E
pub const BG_HEADER: Color32 = Color32::from_rgb(23, 19, 32); // #171320
pub const BG_COMPOSER: Color32 = Color32::from_rgb(25, 20, 34); // #191422
pub const BG_USER_BUBBLE: Color32 = Color32::from_rgb(48, 36, 64); // #302440
pub const BG_REASONING: Color32 = Color32::from_rgb(22, 18, 34);
pub const BORDER_VIOLET: Color32 = Color32::from_rgb(81, 64, 101); // #514065
pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(46, 37, 62);
pub const ACCENT_VIOLET: Color32 = Color32::from_rgb(152, 114, 248);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(238, 234, 248);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(166, 156, 190);
pub const TEXT_DIM: Color32 = Color32::from_rgb(120, 112, 144);

pub fn sidebar_frame() -> eframe::egui::Frame {
    eframe::egui::Frame::new()
        .fill(BG_SECONDARY)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(10))
}

pub fn header_frame() -> eframe::egui::Frame {
    eframe::egui::Frame::new()
        .fill(BG_HEADER)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 9))
}

pub fn user_bubble_frame() -> eframe::egui::Frame {
    eframe::egui::Frame::new()
        .fill(BG_USER_BUBBLE)
        .stroke(Stroke::new(1.0_f32, BORDER_VIOLET))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(16, 11))
}

pub fn assistant_canvas_frame() -> eframe::egui::Frame {
    eframe::egui::Frame::new()
        .fill(Color32::TRANSPARENT)
        .inner_margin(Margin::symmetric(6, 4))
}

pub fn reasoning_frame() -> eframe::egui::Frame {
    eframe::egui::Frame::new()
        .fill(BG_REASONING)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(12, 8))
}

pub fn composer_frame() -> eframe::egui::Frame {
    eframe::egui::Frame::new()
        .fill(BG_COMPOSER)
        .stroke(Stroke::new(1.2_f32, BORDER_VIOLET))
        .corner_radius(CornerRadius::same(14))
        .inner_margin(Margin::symmetric(14, 10))
}

pub fn inspector_frame() -> eframe::egui::Frame {
    eframe::egui::Frame::new()
        .fill(BG_SECONDARY)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::same(12))
}
