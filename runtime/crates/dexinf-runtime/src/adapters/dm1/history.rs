use anyhow::{Result, ensure};
use dexinf_core::InferenceRequest;
use std::{collections::VecDeque, time::Instant};

use super::input::{MAX_HISTORY as HISTORY_SLOTS, RGB_BYTES};
pub(super) const MAX_SESSIONS: usize = 32;
const MAX_DRAFT_KEYS: usize = 8;
const MAX_TRAJECTORIES: usize = 6;
const MAX_DRAFT_TOKENS: usize = 2560;
const DRAFT_STOP: u32 = 248046;
const CONTROL_HZ: f64 = 30.0;
const TICK_EPSILON: f64 = 1e-7;

struct Frame {
    timestamp: f64,
    rgb: Box<[u8]>,
}

struct Episode {
    id: String,
    frames: VecDeque<Frame>,
    last_time: f64,
    next_tick: Option<f64>,
}

struct Draft {
    session: String,
    instruction: String,
    tokens: Vec<u32>,
}

pub(super) struct History {
    sessions: VecDeque<Episode>,
    drafts: VecDeque<Draft>,
    clock: Instant,
}

impl Default for History {
    fn default() -> Self {
        Self {
            sessions: VecDeque::new(),
            drafts: VecDeque::new(),
            clock: Instant::now(),
        }
    }
}

impl History {
    /// Returns one age per valid RGB triad, in oldest-first order.
    pub(super) fn read(
        &self,
        req: &InferenceRequest,
        explicit: Option<usize>,
        dst: &mut Vec<u8>,
    ) -> Result<(f64, Vec<f64>)> {
        ensure!(
            req.session_id
                .as_ref()
                .is_none_or(|id| !id.trim().is_empty()),
            "session_id must be a nonblank string"
        );
        let now = req
            .obs_timestamp_s
            .or_else(|| req.control_step.map(|step| step as f64 / CONTROL_HZ))
            .unwrap_or_else(|| self.clock.elapsed().as_secs_f64());
        ensure!(now.is_finite(), "obs_timestamp_s must be finite");

        let episode = req
            .session_id
            .as_deref()
            .and_then(|id| self.sessions.iter().find(|entry| entry.id == id));
        ensure!(
            episode.is_none_or(|entry| now >= entry.last_time),
            "observation time moved backwards; reset the session before a new episode"
        );

        if let Some(count) = explicit {
            ensure!(
                count <= HISTORY_SLOTS && dst.len() == count * RGB_BYTES,
                "invalid explicit RGB history"
            );
            return Ok((now, (1..=count).rev().map(|age| age as f64).collect()));
        }

        dst.clear();
        let mut ages = Vec::new();
        if let Some(episode) = episode {
            for frame in &episode.frames {
                let age = now - frame.timestamp;
                if age > 0.0 && age <= HISTORY_SLOTS as f64 {
                    dst.extend_from_slice(&frame.rgb);
                    ages.push(age);
                }
            }
        }
        Ok((now, ages))
    }

    /// Publish a successfully completed inference into its episode.
    pub(super) fn commit(
        &mut self,
        req: &InferenceRequest,
        now: f64,
        current: &[u8],
        mut tokens: Vec<u32>,
    ) {
        let Some(id) = req.session_id.as_deref() else {
            return;
        };
        debug_assert_eq!(current.len(), RGB_BYTES);

        let mut episode = if let Some(index) = self.sessions.iter().position(|entry| entry.id == id)
        {
            self.sessions.remove(index).unwrap()
        } else {
            if self.sessions.len() == MAX_SESSIONS {
                let evicted = self.sessions.pop_front().unwrap();
                self.clear_draft(Some(&evicted.id));
            }
            Episode {
                id: id.to_owned(),
                frames: VecDeque::new(),
                last_time: now,
                next_tick: None,
            }
        };

        while episode
            .frames
            .front()
            .is_some_and(|frame| now - frame.timestamp > HISTORY_SLOTS as f64)
        {
            episode.frames.pop_front();
        }
        let due = episode
            .next_tick
            .is_none_or(|tick| now + TICK_EPSILON >= tick);
        let newer = episode
            .frames
            .back()
            .is_none_or(|frame| now > frame.timestamp);
        if due && newer {
            if episode.frames.len() == HISTORY_SLOTS {
                episode.frames.pop_front();
            }
            episode.frames.push_back(Frame {
                timestamp: now,
                rgb: current.into(),
            });
            episode.next_tick = Some(match episode.next_tick {
                Some(tick) => tick + (1.0 + (now + TICK_EPSILON - tick).trunc()),
                None => now + 1.0,
            });
        }
        episode.last_time = now;
        self.sessions.push_back(episode);

        let Some(stop) = tokens
            .iter()
            .take(MAX_DRAFT_TOKENS)
            .position(|&token| token == DRAFT_STOP)
        else {
            return;
        };
        tokens.truncate(stop + 1);
        // The ABI gets a contiguous, newest-first prefix of complete trajectories.
        if let Some(index) = self
            .drafts
            .iter()
            .position(|draft| draft.session == id && draft.instruction == req.instruction)
        {
            let mut draft = self.drafts.remove(index).unwrap();
            for trajectory in draft
                .tokens
                .split_inclusive(|&token| token == DRAFT_STOP)
                .take(MAX_TRAJECTORIES - 1)
            {
                if tokens.len() + trajectory.len() > MAX_DRAFT_TOKENS {
                    break;
                }
                tokens.extend_from_slice(trajectory);
            }
            draft.tokens = tokens;
            self.drafts.push_back(draft);
        } else {
            if self.drafts.len() == MAX_DRAFT_KEYS {
                self.drafts.pop_front();
            }
            self.drafts.push_back(Draft {
                session: id.to_owned(),
                instruction: req.instruction.clone(),
                tokens,
            });
        }
    }

    pub(super) fn reset(&mut self, id: Option<&str>) {
        if let Some(id) = id {
            self.sessions.retain(|episode| episode.id != id);
            self.clear_draft(Some(id));
        } else {
            self.sessions.clear();
            self.drafts.clear();
        }
    }

    pub(super) fn draft(&self, req: &InferenceRequest) -> &[u32] {
        let Some(id) = req.session_id.as_deref() else {
            return &[];
        };
        self.drafts
            .iter()
            .find(|draft| draft.session == id && draft.instruction == req.instruction)
            .map_or(&[], |draft| draft.tokens.as_slice())
    }

    pub(super) fn clear_draft(&mut self, id: Option<&str>) {
        if let Some(id) = id {
            self.drafts.retain(|draft| draft.session != id);
        }
    }
}

#[cfg(test)]
mod tests;
