use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

const PLAYER_WIDTH: f64 = 0.6_f32 as f64;
const PLAYER_HEIGHT: f64 = 1.8_f32 as f64;
const PLAYER_EYE_HEIGHT: f64 = 1.62_f32 as f64;
const ATTACK_COOLDOWN_TICKS: f64 = 20.0;
const SURVIVAL_REACH: f64 = 3.0;
const TARGET_PICK_EXPANSION: f64 = 0.0;
const GRAVITY: f64 = 0.08;
const AIR_DRAG: f64 = 0.98_f32 as f64;
const AIR_FRICTION: f64 = 0.91_f32 as f64;
const GROUND_SLIPPERINESS: f64 = 0.6_f32 as f64;
const JUMP_VELOCITY: f64 = 0.42_f32 as f64;
const MOVEMENT_INPUT_EPSILON: f64 = 1.0e-7;
const ARMOR_DAMAGE_DIVISOR: f64 = 25.0;
const MAX_ARMOR_REDUCTION: f64 = 20.0;
const INVULNERABILITY_TICKS: u8 = 20;
const TERMINAL_WIN: f32 = 1.0;
const TERMINAL_LOSS: f32 = -1.0;
const TIME_COST_PER_TICK: f32 = 0.0002;
pub const POLICY_OBS_DIM: usize = 96;
const POLICY_HISTORY: usize = 4;
const SNEAK_HEIGHT: f64 = 1.5_f32 as f64;
const SNEAK_EYE_HEIGHT: f64 = 1.27_f32 as f64;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Action {
    pub forward: i8,
    pub strafe: i8,
    pub jump: bool,
    pub sprint: bool,
    pub sneak: bool,
    pub attack: bool,
    pub yaw_delta: f32,
    pub pitch_delta: f32,
}

impl Action {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !(-1..=1).contains(&self.forward) || !(-1..=1).contains(&self.strafe) {
            return Err("movement inputs must be -1, 0, or 1");
        }
        if !self.yaw_delta.is_finite() || !self.pitch_delta.is_finite() {
            return Err("look deltas must be finite");
        }
        Ok(self)
    }

    fn encode(self, output: &mut Vec<u8>) {
        output.push(self.forward as u8);
        output.push(self.strafe as u8);
        output.push((self.jump as u8) | ((self.sprint as u8) << 1) | ((self.attack as u8) << 2) | ((self.sneak as u8) << 3));
        output.extend_from_slice(&self.yaw_delta.to_le_bytes());
        output.extend_from_slice(&self.pitch_delta.to_le_bytes());
    }

    fn decode(input: &[u8]) -> Result<Self, &'static str> {
        let flags = input[2];
        if flags & !0b1111 != 0 {
            return Err("replay contains unsupported action flags");
        }
        Action {
            forward: input[0] as i8,
            strafe: input[1] as i8,
            jump: flags & 1 != 0,
            sprint: flags & 2 != 0,
            attack: flags & 4 != 0,
            sneak: flags & 8 != 0,
            yaw_delta: f32::from_le_bytes(input[3..7].try_into().unwrap()),
            pitch_delta: f32::from_le_bytes(input[7..11].try_into().unwrap()),
        }
        .validate()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Equipment {
    pub attack_damage: f64,
    pub attack_speed: f64,
    pub armor: f64,
    pub toughness: f64,
    pub knockback_resistance: f64,
}

impl Default for Equipment {
    fn default() -> Self {
        Self {
            attack_damage: 6.0,
            attack_speed: 1.6,
            armor: 0.0,
            toughness: 0.0,
            knockback_resistance: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Spawn {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub yaw: f32,
    pub pitch: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ArenaGeometry {
    pub half_width: f64,
    pub half_depth: f64,
    pub floor_y: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct CombatEvent {
    damage_dealt: f64,
    damage_taken: f64,
    hit: bool,
    critical: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct PolicyHistory {
    action: Action,
    event: CombatEvent,
}

#[derive(Clone, Debug)]
struct ArenaState {
    x: [f64; 2],
    y: [f64; 2],
    z: [f64; 2],
    vx: [f64; 2],
    vy: [f64; 2],
    fall_distance: [f32; 2],
    vz: [f64; 2],
    yaw: [f32; 2],
    pitch: [f32; 2],
    health: [f64; 2],
    equipment: [Equipment; 2],
    cooldown_ticks: [f64; 2],
    hurt_ticks: [u8; 2],
    invulnerability_ticks: [u8; 2],
    last_hurt_damage: [f64; 2],
    on_ground: [bool; 2],
    sprinting: [bool; 2],
    sneaking: [bool; 2],
    visible_delta: [[f32; 3]; 2],
    last_attack_age: [u8; 2],
    history: [[PolicyHistory; POLICY_HISTORY]; 2],
    history_head: u8,
    events: [CombatEvent; 2],
    observations: [[f64; 32]; 2],
    rewards: [f32; 2],
    terminated: bool,
    tick: u64,
    theo_hitcd: i32,
    opponent_seed: u64,
}

impl ArenaState {
    fn reset(&mut self, spawns: [Spawn; 2], equipment: [Equipment; 2], floor_y: f64) {
        self.x = [spawns[0].x, spawns[1].x];
        self.y = [spawns[0].y, spawns[1].y];
        self.z = [spawns[0].z, spawns[1].z];
        self.vx = [0.0; 2];
        self.vy = [0.0; 2];
        self.fall_distance = [0.0; 2];
        self.vz = [0.0; 2];
        self.yaw = [wrap_yaw(spawns[0].yaw), wrap_yaw(spawns[1].yaw)];
        self.pitch = [clamp_pitch(spawns[0].pitch), clamp_pitch(spawns[1].pitch)];
        self.health = [20.0; 2];
        self.equipment = equipment;
        self.cooldown_ticks = [0.0; 2];
        self.hurt_ticks = [0; 2];
        self.invulnerability_ticks = [0; 2];
        self.last_hurt_damage = [0.0; 2];
        self.on_ground = [self.y[0] <= floor_y, self.y[1] <= floor_y];
        self.sprinting = [false; 2];
        self.sneaking = [false; 2];
        self.visible_delta = [[0.0; 3]; 2];
        self.last_attack_age = [20; 2];
        self.history = [[PolicyHistory::default(); POLICY_HISTORY]; 2];
        self.history_head = 0;
        self.events = [CombatEvent::default(); 2];
        self.observations = [[0.0; 32]; 2];
        self.rewards = [0.0; 2];
        self.terminated = false;
        self.tick = 0;
        self.theo_hitcd = 0;
        self.update_observations();
    }

    fn simulate_tick(&mut self, actions: [Action; 2], geometry: ArenaGeometry, tick: u64, track_policy: bool) {
        // A terminal arena is frozen until the caller explicitly resets it. Without
        // this guard, post-terminal steps could advance the winner, consume time
        // cost, and make replay/training telemetry appear to contain extra combat.
        if self.terminated {
            self.events = [CombatEvent::default(); 2];
            self.rewards = [0.0; 2];
            self.tick = tick;
            self.update_observations();
            return;
        }
        let old_health = self.health;
        let old_positions = if track_policy { [[self.x[0], self.y[0], self.z[0]], [self.x[1], self.y[1], self.z[1]]] } else { [[0.0; 3]; 2] };
        self.events = [CombatEvent::default(); 2];
        for player in 0..2 {
            if self.invulnerability_ticks[player] > 0 {
                self.invulnerability_ticks[player] -= 1;
            }
            if self.hurt_ticks[player] > 0 {
                self.hurt_ticks[player] -= 1;
            }
            let action = actions[player];
            self.yaw[player] = wrap_yaw(self.yaw[player] + action.yaw_delta);
            self.pitch[player] = clamp_pitch(self.pitch[player] + action.pitch_delta);
            let period = attack_period(self.equipment[player].attack_speed);
            self.cooldown_ticks[player] = (self.cooldown_ticks[player] + 1.0).min(period);
            self.sneaking[player] = action.sneak;
            self.sprinting[player] = action.sprint && action.forward > 0 && !action.sneak;
        }
        // CarpetPVP's action pack dispatches attack before the player movement
        // tick. A target hit now moves under knockback in this same tick.
        for attacker in 0..2 {
            if actions[attacker].attack && self.health[attacker] > 0.0 {
                let strength = self.attack_strength(attacker);
                self.cooldown_ticks[attacker] = 0.0;
                self.try_attack(attacker, strength);
            }
        }
        for player in 0..2 {
            self.move_player(player, actions[player], geometry);
        }
        self.resolve_player_collision();

        self.terminated = self.health[0] <= 0.0 || self.health[1] <= 0.0;
        let mut reward = [
            ((old_health[1] - self.health[1]) - (old_health[0] - self.health[0])) as f32 / 20.0
                - TIME_COST_PER_TICK,
            ((old_health[0] - self.health[0]) - (old_health[1] - self.health[1])) as f32 / 20.0
                - TIME_COST_PER_TICK,
        ];
        if self.terminated {
            let outcome = match (self.health[0] > 0.0, self.health[1] > 0.0) {
                (true, false) => [TERMINAL_WIN, TERMINAL_LOSS],
                (false, true) => [TERMINAL_LOSS, TERMINAL_WIN],
                _ => [0.0, 0.0],
            };
            reward[0] += outcome[0];
            reward[1] += outcome[1];
        }
        self.rewards = reward;
        self.tick = tick;
        self.update_observations();
        if track_policy {
            let head = self.history_head as usize;
            for player in 0..2 {
                self.visible_delta[player] = [
                    (self.x[player] - old_positions[player][0]) as f32,
                    (self.y[player] - old_positions[player][1]) as f32,
                    (self.z[player] - old_positions[player][2]) as f32,
                ];
                self.last_attack_age[player] = if actions[player].attack { 0 } else { self.last_attack_age[player].saturating_add(1).min(20) };
                self.history[player][head] = PolicyHistory { action: actions[player], event: self.events[player] };
            }
            self.history_head = ((head + 1) % POLICY_HISTORY) as u8;
        }
    }

    fn try_attack(&mut self, attacker: usize, strength: f64) {
        let target = 1 - attacker;
        if self.health[target] <= 0.0 || !self.has_line_of_sight_to_target(attacker, target) {
            return;
        }
        let critical = self.is_critical(attacker, strength);
        // Minecraft computes attack damage as a float before armor is applied.
        let mut raw = (self.equipment[attacker].attack_damage as f32
            * (0.2_f32 + (strength as f32) * (strength as f32) * 0.8_f32))
            as f32;
        if critical {
            raw *= 1.5_f32;
        }
        if raw <= 0.0 {
            return;
        }
        let full_hit = self.invulnerability_ticks[target] <= 10;
        if !full_hit && f64::from(raw) <= self.last_hurt_damage[target] {
            return;
        }
        let effective_raw = if full_hit {
            f64::from(raw)
        } else {
            f64::from(raw) - self.last_hurt_damage[target]
        };
        let damage = apply_armor(
            effective_raw,
            self.equipment[target].armor.floor(),
            self.equipment[target].toughness,
        );
        self.health[target] = (self.health[target] - damage).max(0.0);
        self.last_hurt_damage[target] = f64::from(raw);
        if full_hit {
            self.hurt_ticks[target] = 10;
            self.invulnerability_ticks[target] = INVULNERABILITY_TICKS;
            let dx = self.x[attacker] - self.x[target];
            let dz = self.z[attacker] - self.z[target];
            self.apply_knockback(target, 0.4, dx, dz);
        }
        if self.sprinting[attacker] && strength > 0.9 {
            let yaw = f64::from(self.yaw[attacker]).to_radians();
            self.apply_knockback(target, 0.5, yaw.sin(), -yaw.cos());
            self.vx[attacker] *= 0.6;
            self.vz[attacker] *= 0.6;
            self.sprinting[attacker] = false;
        }
        self.events[attacker].damage_dealt += damage;
        self.events[attacker].hit = true;
        self.events[attacker].critical = critical;
        self.events[target].damage_taken += damage;
    }

    fn move_player(&mut self, player: usize, action: Action, geometry: ArenaGeometry) {
        if self.health[player] <= 0.0 {
            return;
        }

        for velocity in [
            &mut self.vx[player],
            &mut self.vy[player],
            &mut self.vz[player],
        ] {
            if velocity.abs() < 0.003 {
                *velocity = 0.0;
            }
        }

        if action.jump && self.on_ground[player] {
            self.vy[player] = JUMP_VELOCITY;
            self.on_ground[player] = false;
            if self.sprinting[player] {
                let yaw = f64::from(self.yaw[player]).to_radians();
                self.vx[player] -= yaw.sin() * 0.2;
                self.vz[player] += yaw.cos() * 0.2;
            }
        }

        // LivingEntity.tickMovement scales digital input by a float 0.98F.
        let sneak_scale = if action.sneak { 0.3_f32 } else { 1.0_f32 };
        let mut forward = f64::from(f32::from(action.forward) * sneak_scale * 0.98_f32);
        let mut strafe = f64::from(f32::from(action.strafe) * sneak_scale * 0.98_f32);
        let was_grounded = self.on_ground[player];
        let input_length_sq = forward * forward + strafe * strafe;
        if input_length_sq > MOVEMENT_INPUT_EPSILON {
            let inv_length = 1.0 / input_length_sq.sqrt().max(1.0);
            forward *= inv_length;
            strafe *= inv_length;

            let yaw = f64::from(self.yaw[player]).to_radians();
            let direction_x = strafe * yaw.cos() - forward * yaw.sin();
            let direction_z = forward * yaw.cos() + strafe * yaw.sin();
            let movement_speed = if self.sprinting[player] {
                f64::from(0.13_f32)
            } else {
                f64::from(0.1_f32)
            };
            let acceleration = if was_grounded {
                f64::from(
                    (movement_speed as f32)
                        * (0.21600002_f32 / (GROUND_SLIPPERINESS as f32).powi(3)),
                )
            } else {
                f64::from(0.02_f32)
            };
            self.vx[player] += direction_x * acceleration;
            self.vz[player] += direction_z * acceleration;
        }

        self.x[player] += self.vx[player];
        self.y[player] += self.vy[player];
        self.z[player] += self.vz[player];

        let min_x = -geometry.half_width + PLAYER_WIDTH / 2.0;
        let max_x = geometry.half_width - PLAYER_WIDTH / 2.0;
        let min_z = -geometry.half_depth + PLAYER_WIDTH / 2.0;
        let max_z = geometry.half_depth - PLAYER_WIDTH / 2.0;
        if self.x[player] < min_x {
            self.x[player] = min_x;
            self.vx[player] = 0.0;
        } else if self.x[player] > max_x {
            self.x[player] = max_x;
            self.vx[player] = 0.0;
        }
        if self.z[player] < min_z {
            self.z[player] = min_z;
            self.vz[player] = 0.0;
        } else if self.z[player] > max_z {
            self.z[player] = max_z;
            self.vz[player] = 0.0;
        }

        if self.y[player] <= geometry.floor_y {
            self.y[player] = geometry.floor_y;
            self.vy[player] = 0.0;
            self.fall_distance[player] = 0.0;
            self.on_ground[player] = true;
        } else {
            self.on_ground[player] = false;
            if self.vy[player] < 0.0 {
                self.fall_distance[player] += (-self.vy[player]) as f32;
            }
        }
        self.vy[player] = (self.vy[player] - GRAVITY) * AIR_DRAG;

        let horizontal_drag = if was_grounded {
            f64::from((GROUND_SLIPPERINESS as f32) * 0.91_f32)
        } else {
            AIR_FRICTION
        };
        self.vx[player] *= horizontal_drag;
        self.vz[player] *= horizontal_drag;
    }

    fn resolve_player_collision(&mut self) {
        let overlap_x = PLAYER_WIDTH - (self.x[0] - self.x[1]).abs();
        let overlap_z = PLAYER_WIDTH - (self.z[0] - self.z[1]).abs();
        let overlap_y =
            self.y[0] + self.height(0) > self.y[1] && self.y[1] + self.height(1) > self.y[0];
        if overlap_x <= 0.0 || overlap_z <= 0.0 || !overlap_y {
            return;
        }
        // Entity.pushAwayFrom adds velocity; it does not teleport overlapping players apart.
        let mut dx = self.x[1] - self.x[0];
        let mut dz = self.z[1] - self.z[0];
        let mut scale = dx.abs().max(dz.abs());
        if scale < f64::from(0.01_f32) {
            return;
        }
        scale = scale.sqrt();
        dx /= scale;
        dz /= scale;
        let limit = (1.0 / scale).min(1.0);
        let impulse_x = dx * limit * f64::from(0.05_f32);
        let impulse_z = dz * limit * f64::from(0.05_f32);
        self.vx[0] -= impulse_x;
        self.vz[0] -= impulse_z;
        self.vx[1] += impulse_x;
        self.vz[1] += impulse_z;
    }

    fn height(&self, player: usize) -> f64 {
        if self.sneaking[player] {
            SNEAK_HEIGHT
        } else {
            PLAYER_HEIGHT
        }
    }

    fn eye_height(&self, player: usize) -> f64 {
        if self.sneaking[player] {
            SNEAK_EYE_HEIGHT
        } else {
            PLAYER_EYE_HEIGHT
        }
    }

    fn attack_strength(&self, player: usize) -> f64 {
        ((self.cooldown_ticks[player] + 0.5) / attack_period(self.equipment[player].attack_speed))
            .clamp(0.0, 1.0)
    }

    fn is_critical(&self, player: usize, strength: f64) -> bool {
        !self.on_ground[player]
            && self.fall_distance[player] > 0.0
            && !self.sprinting[player]
            && strength > 0.9
    }

    fn has_line_of_sight_to_target(&self, attacker: usize, target: usize) -> bool {
        let yaw = f64::from(self.yaw[attacker]).to_radians();
        let pitch = f64::from(self.pitch[attacker]).to_radians();
        let direction = [
            -yaw.sin() * pitch.cos(),
            -pitch.sin(),
            yaw.cos() * pitch.cos(),
        ];
        let origin = [
            self.x[attacker],
            self.y[attacker] + self.eye_height(attacker),
            self.z[attacker],
        ];
        let half = PLAYER_WIDTH / 2.0 + TARGET_PICK_EXPANSION;
        let minimum = [
            self.x[target] - half,
            self.y[target] - TARGET_PICK_EXPANSION,
            self.z[target] - half,
        ];
        let maximum = [
            self.x[target] + half,
            self.y[target] + self.height(target) + TARGET_PICK_EXPANSION,
            self.z[target] + half,
        ];
        ray_intersects_aabb(origin, direction, minimum, maximum, SURVIVAL_REACH)
    }

    fn apply_knockback(&mut self, target: usize, strength: f64, dx: f64, dz: f64) {
        let length = (dx * dx + dz * dz).sqrt();
        if length <= f64::EPSILON {
            return;
        }
        let resistance = self.equipment[target].knockback_resistance.clamp(0.0, 1.0);
        let strength = strength * (1.0 - resistance);
        self.vx[target] = self.vx[target] * 0.5 - dx / length * strength;
        self.vz[target] = self.vz[target] * 0.5 - dz / length * strength;
        if self.on_ground[target] {
            self.vy[target] = (self.vy[target] * 0.5 + strength).min(0.4);
        }
    }

    fn update_observations(&mut self) {
        for player in 0..2 {
            let opponent = 1 - player;
            let relative_x = self.x[opponent] - self.x[player];
            let relative_y = self.y[opponent] - self.y[player];
            let relative_z = self.z[opponent] - self.z[player];
            let event = self.events[player];
            self.observations[player] = [
                self.x[player],
                self.y[player],
                self.z[player],
                self.vx[player],
                self.vy[player],
                self.vz[player],
                f64::from(self.yaw[player]),
                f64::from(self.pitch[player]),
                self.health[player],
                self.equipment[player].armor,
                self.equipment[player].toughness,
                self.attack_strength(player),
                f64::from(self.on_ground[player]),
                f64::from(self.sprinting[player]),
                self.x[opponent],
                self.y[opponent],
                self.z[opponent],
                self.vx[opponent],
                self.vy[opponent],
                self.vz[opponent],
                f64::from(self.yaw[opponent]),
                f64::from(self.pitch[opponent]),
                self.health[opponent],
                self.attack_strength(opponent),
                relative_x,
                relative_y,
                relative_z,
                (relative_x * relative_x + relative_y * relative_y + relative_z * relative_z)
                    .sqrt(),
                event.damage_dealt,
                event.damage_taken,
                f64::from(event.hit),
                f64::from(event.critical),
            ];
        }
    }
}

pub struct Simulator {
    arenas: Vec<ArenaState>,
    geometry: ArenaGeometry,
    spawns: [Spawn; 2],
    equipment: [Equipment; 2],
    pool: ThreadPool,
    workers: usize,
    tick: u64,
    recording: Option<Vec<Action>>,
    recording_capacity: usize,
    replay: Vec<Action>,
    replay_frames: usize,
    replay_cursor: usize,
    opponent: OpponentPolicy,
    policy_actions: Vec<Action>,
    policy_tracking: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpponentPolicy {
    None,
    ReferenceChaser,
    MediumVaried,
    HardVaried,
    TheoMap14HardBase,
    TheoHardReconstructed,
}

impl Simulator {
    pub fn new(arenas: usize, workers: usize) -> Result<Self, String> {
        Self::with_geometry(
            arenas,
            workers,
            ArenaGeometry {
                half_width: 8.0,
                half_depth: 8.0,
                floor_y: 0.0,
            },
        )
    }

    pub fn with_geometry(
        arenas: usize,
        workers: usize,
        geometry: ArenaGeometry,
    ) -> Result<Self, String> {
        if arenas == 0 {
            return Err("arena count must be greater than zero".to_owned());
        }
        validate_geometry(geometry)?;
        let pool = make_pool(workers)?;
        let spawns = default_spawns();
        let equipment = [Equipment::default(); 2];
        let mut batch = Self {
            arenas: Vec::with_capacity(arenas),
            geometry,
            spawns,
            equipment,
            pool,
            workers,
            tick: 0,
            recording: None,
            recording_capacity: 0,
            replay: Vec::new(),
            replay_frames: 0,
            replay_cursor: 0,
            opponent: OpponentPolicy::None,
            policy_actions: vec![Action::default(); arenas * 2],
            policy_tracking: false,
        };
        for _ in 0..arenas {
            let mut arena = empty_arena(equipment);
            arena.reset(spawns, equipment, geometry.floor_y);
            batch.arenas.push(arena);
        }
        Ok(batch)
    }

    pub fn arena_count(&self) -> usize {
        self.arenas.len()
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn set_opponent(&mut self, opponent: &str) -> Result<(), String> {
        self.opponent = match opponent {
            "none" => OpponentPolicy::None,
            "reference_chaser" => OpponentPolicy::ReferenceChaser,
            "medium_varied" => OpponentPolicy::MediumVaried,
            "hard_varied" => OpponentPolicy::HardVaried,
            "theo_map14_hard_base" => OpponentPolicy::TheoMap14HardBase,
            "theo_hard_reconstructed" => OpponentPolicy::TheoHardReconstructed,
            "theo_hard" => return Err("Theo Hard is not integrated; use theo_map14_hard_base for the limited map-derived reference policy".to_owned()),
            _ => return Err("unknown opponent; choose none, reference_chaser, theo_map14_hard_base, or theo_hard_reconstructed".to_owned()),
        };
        Ok(())
    }

    pub fn set_workers(&mut self, workers: usize) -> Result<(), String> {
        let pool = make_pool(workers)?;
        self.pool = pool;
        self.workers = workers;
        Ok(())
    }

    pub fn set_equipment(
        &mut self,
        player_slot: usize,
        equipment: Equipment,
    ) -> Result<(), String> {
        if player_slot >= 2 {
            return Err("player slot must be 0 or 1".to_owned());
        }
        validate_equipment(equipment)?;
        self.equipment[player_slot] = equipment;
        for arena in &mut self.arenas {
            arena.equipment[player_slot] = equipment;
        }
        Ok(())
    }

    pub fn reset(&mut self, seed: u64, spawns: Option<&[Spawn]>) -> Result<(), String> {
        if let Some(spawns) = spawns {
            if spawns.len() != self.arena_count() * 2 {
                return Err("spawn list must contain two entries per arena".to_owned());
            }
            for spawn in spawns {
                validate_spawn(*spawn)?;
            }
            for (arena_index, arena) in self.arenas.iter_mut().enumerate() {
                arena.opponent_seed = SplitMix64(seed ^ (arena_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).next_u64();
                arena.reset(
                    [spawns[arena_index * 2], spawns[arena_index * 2 + 1]],
                    self.equipment,
                    self.geometry.floor_y,
                );
            }
        } else {
            for (arena_index, arena) in self.arenas.iter_mut().enumerate() {
                arena.opponent_seed = SplitMix64(seed ^ (arena_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).next_u64();
                arena.reset(
                    seeded_spawns(seed, arena_index, self.geometry),
                    self.equipment,
                    self.geometry.floor_y,
                );
            }
        }
        self.tick = 0;
        self.replay_cursor = 0;
        Ok(())
    }

    pub fn step(&mut self, actions: &[Action]) -> Result<(), String> {
        if actions.len() != self.arena_count() * 2 {
            return Err("action list must contain two entries per arena".to_owned());
        }
        for action in actions {
            action.validate().map_err(str::to_owned)?;
        }
        let actions = if self.opponent != OpponentPolicy::None {
            self.policy_actions.copy_from_slice(actions);
            for (index, arena) in self.arenas.iter_mut().enumerate() {
                self.policy_actions[index * 2 + 1] = match self.opponent {
                    OpponentPolicy::ReferenceChaser => reference_chaser_action(arena),
                    OpponentPolicy::MediumVaried => varied_sword_action(arena, false),
                    OpponentPolicy::HardVaried => varied_sword_action(arena, true),
                    OpponentPolicy::TheoMap14HardBase => theo_map14_hard_base_action(arena),
                    OpponentPolicy::TheoHardReconstructed => theo_hard_reconstructed_action(arena),
                    OpponentPolicy::None => unreachable!(),
                };
            }
            self.policy_actions.as_slice()
        } else {
            actions
        };
        if let Some(recording) = &self.recording {
            if recording.len() + actions.len() > self.recording_capacity {
                return Err("replay recording capacity reached; reserve more frames".to_owned());
            }
        }
        if let Some(recording) = &mut self.recording {
            recording.extend_from_slice(actions);
        }
        let next_tick = self.tick + 1;
        advance_arenas(
            &mut self.arenas,
            &self.pool,
            self.geometry,
            actions,
            next_tick,
            self.workers,
            self.policy_tracking,
        );
        self.tick = next_tick;
        Ok(())
    }

    pub fn step_replay(&mut self) -> Result<(), String> {
        let players_per_frame = self.arena_count() * 2;
        if self.replay_cursor >= self.replay_frames {
            return Err("replay has no remaining frames".to_owned());
        }
        let start = self.replay_cursor * players_per_frame;
        let end = start + players_per_frame;
        let actions = &self.replay[start..end];
        if let Some(recording) = &mut self.recording {
            if recording.len() + actions.len() > self.recording_capacity {
                return Err("replay recording capacity reached; reserve more frames".to_owned());
            }
            recording.extend_from_slice(actions);
        }
        let next_tick = self.tick + 1;
        advance_arenas(
            &mut self.arenas,
            &self.pool,
            self.geometry,
            actions,
            next_tick,
            self.workers,
            false,
        );
        self.tick = next_tick;
        self.replay_cursor += 1;
        Ok(())
    }

    pub fn start_recording(&mut self, reserve_frames: usize) -> Result<(), String> {
        if reserve_frames == 0 {
            return Err("replay recording capacity must be positive".to_owned());
        }
        let capacity = self
            .arena_count()
            .checked_mul(2)
            .and_then(|agents| agents.checked_mul(reserve_frames))
            .ok_or_else(|| "replay recording capacity overflow".to_owned())?;
        self.recording = Some(Vec::with_capacity(capacity));
        self.recording_capacity = capacity;
        Ok(())
    }

    pub fn stop_recording(&mut self) {
        self.recording = None;
        self.recording_capacity = 0;
    }

    pub fn recorded_replay(&self) -> Result<Vec<u8>, String> {
        let recording = self
            .recording
            .as_ref()
            .ok_or_else(|| "recording is not active".to_owned())?;
        if recording.len() % (self.arena_count() * 2) != 0 {
            return Err("recording has an incomplete frame".to_owned());
        }
        let frames = recording.len() / (self.arena_count() * 2);
        let mut bytes = Vec::with_capacity(12 + recording.len() * 11);
        bytes.extend_from_slice(b"NPR1");
        bytes.extend_from_slice(&(self.arena_count() as u32).to_le_bytes());
        bytes.extend_from_slice(&(frames as u32).to_le_bytes());
        for action in recording {
            action.encode(&mut bytes);
        }
        Ok(bytes)
    }

    pub fn load_replay(&mut self, bytes: &[u8]) -> Result<usize, String> {
        if bytes.len() < 12 || &bytes[..4] != b"NPR1" {
            return Err("invalid replay header".to_owned());
        }
        let arenas = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let frames = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if arenas != self.arena_count() {
            return Err("replay arena count does not match simulator".to_owned());
        }
        let action_count = arenas
            .checked_mul(2)
            .and_then(|agents| agents.checked_mul(frames))
            .ok_or_else(|| "replay action count overflow".to_owned())?;
        let expected_len = 12usize
            .checked_add(
                action_count
                    .checked_mul(11)
                    .ok_or_else(|| "replay byte length overflow".to_owned())?,
            )
            .ok_or_else(|| "replay byte length overflow".to_owned())?;
        if bytes.len() != expected_len {
            return Err("replay has an invalid length".to_owned());
        }
        let mut actions = Vec::with_capacity(action_count);
        for chunk in bytes[12..].chunks_exact(11) {
            actions.push(Action::decode(chunk).map_err(str::to_owned)?);
        }
        self.replay = actions;
        self.replay_frames = frames;
        self.replay_cursor = 0;
        Ok(frames)
    }

    pub fn observations(&self) -> Vec<[f64; 32]> {
        self.arenas
            .iter()
            .flat_map(|arena| arena.observations)
            .collect()
    }

    pub fn rewards(&self) -> Vec<f32> {
        self.arenas.iter().flat_map(|arena| arena.rewards).collect()
    }

    pub fn terminated(&self) -> Vec<bool> {
        self.arenas.iter().map(|arena| arena.terminated).collect()
    }

    pub fn trace_state(&self) -> Vec<Vec<f64>> {
        self.arenas
            .iter()
            .flat_map(|arena| {
                (0..2).map(move |player| {
                    let mut state = arena.observations[player].to_vec();
                    state.extend([
                        arena.cooldown_ticks[player],
                        f64::from(arena.hurt_ticks[player]),
                        f64::from(arena.invulnerability_ticks[player]),
                        f64::from(arena.on_ground[player]),
                        f64::from(arena.sprinting[player]),
                        f64::from(arena.sneaking[player]),
                        arena.last_hurt_damage[player],
                        arena.events[player].damage_dealt,
                        arena.events[player].damage_taken,
                        f64::from(arena.events[player].hit),
                        f64::from(arena.events[player].critical),
                    ]);
                    state
                })
            })
            .collect()
    }

    pub fn last_actions(&self) -> Vec<Action> {
        self.policy_actions.clone()
    }

    pub fn tick_count(&self) -> u64 {
        self.tick
    }

    pub fn estimated_state_bytes(&self) -> usize {
        self.arenas.capacity() * std::mem::size_of::<ArenaState>()
            + self.policy_actions.capacity() * std::mem::size_of::<Action>()
            + self.replay.capacity() * std::mem::size_of::<Action>()
            + self.recording.as_ref().map_or(0, |recording| {
                recording.capacity() * std::mem::size_of::<Action>()
            })
    }

    pub fn checksum(&self) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for arena in &self.arenas {
            for value in arena
                .x
                .iter()
                .chain(arena.y.iter())
                .chain(arena.z.iter())
                .chain(arena.vx.iter())
                .chain(arena.vy.iter())
                .chain(arena.vz.iter())
                .chain(arena.health.iter())
            {
                hash ^= value.to_bits();
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        }
        hash
    }
}

// A deliberately simple test opponent. This is not Theo Hard or a trace clone.
fn reference_chaser_action(arena: &ArenaState) -> Action {
    let dx = arena.x[0] - arena.x[1];
    let dy = arena.y[0] - arena.y[1];
    let dz = arena.z[0] - arena.z[1];
    let horizontal = (dx * dx + dz * dz).sqrt();
    let desired_yaw = (-dx).atan2(dz).to_degrees() as f32;
    let desired_pitch = (-dy).atan2(horizontal).to_degrees() as f32;
    let distance = (horizontal * horizontal + dy * dy).sqrt();
    Action {
        forward: if distance > 2.0 { 1 } else { 0 },
        strafe: 0,
        jump: false,
        sprint: distance > 2.5,
        sneak: false,
        attack: distance <= SURVIVAL_REACH
            && arena.cooldown_ticks[1] + 1.5 >= attack_period(arena.equipment[1].attack_speed),
        yaw_delta: wrap_yaw(desired_yaw - arena.yaw[1]),
        pitch_delta: desired_pitch - arena.pitch[1],
    }
}

// Decision rules transcribed from the user's 1.21.11 map, PracticeBot sword,
// swordhit and hit functions, for Hard (difficulty=3) with optional tags off.
// This policy does not claim to reproduce HeRoBot/server command timing or the
// map's Resistance 255 effect. It is not the complete Theo Hard opponent.
fn theo_map14_hard_base_action(arena: &mut ArenaState) -> Action {
    arena.theo_hitcd = arena.theo_hitcd.saturating_sub(1);
    let dx = arena.x[0] - arena.x[1];
    let dy = arena.y[0] - arena.y[1];
    let dz = arena.z[0] - arena.z[1];
    let horizontal = (dx * dx + dz * dz).sqrt();
    let distance = (horizontal * horizontal + dy * dy).sqrt();
    let desired_yaw = (-dx).atan2(dz).to_degrees() as f32;
    let desired_pitch = (-dy).atan2(horizontal).to_degrees() as f32;
    let attack = arena.theo_hitcd <= 0 && distance <= 2.5;
    let stopped = arena.theo_hitcd >= 5 && !attack;
    if attack {
        arena.theo_hitcd = 11;
    }
    Action {
        forward: if stopped { 0 } else { 1 },
        strafe: 0,
        jump: distance <= 2.0,
        sprint: !stopped,
        sneak: false,
        attack,
        yaw_delta: wrap_yaw(desired_yaw - arena.yaw[1]),
        pitch_delta: desired_pitch - arena.pitch[1],
    }
}

// Explicit policy name for the currently implemented reconstructed sword path.
// It intentionally shares only the evidence-backed base rules above; optional
// strafing, critical, shield and randomized tags remain disabled until their
// saved-map state and reference traces are validated.
fn theo_hard_reconstructed_action(arena: &mut ArenaState) -> Action {
    theo_map14_hard_base_action(arena)
}

// Original synthetic sparring policies; not a reconstruction of Theo.
// All actions obey the same movement, cooldown, raycast and reach rules as the learner.
fn varied_sword_action(arena: &ArenaState, hard: bool) -> Action {
    if arena.terminated { return Action::default(); }
    let profile = arena.opponent_seed % 6;
    let mut rng = SplitMix64(arena.opponent_seed ^ (arena.tick / 9).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let flip = if rng.next_u64() & 1 == 0 { -1 } else { 1 };
    let dx = arena.x[0] - arena.x[1];
    let dz = arena.z[0] - arena.z[1];
    let dy = arena.y[0] + arena.height(0) * 0.65 - arena.y[1] - arena.eye_height(1);
    let distance = dx.hypot(dz);
    let lead = if hard { 0.7 } else { 0.2 };
    let tx = dx + arena.vx[0] * lead;
    let tz = dz + arena.vz[0] * lead;
    let noise = if hard { 2.0 } else { 7.0 };
    let yaw = (-tx).atan2(tz).to_degrees() as f32 + rng.uniform(-noise, noise) as f32;
    let pitch = (-dy).atan2(distance.max(0.01)).to_degrees() as f32;
    let turn: f32 = if hard { 45.0 } else { 22.0 };
    let yaw_delta = wrap_yaw(yaw - arena.yaw[1]).clamp(-turn, turn);
    let pitch_delta = (pitch - arena.pitch[1]).clamp(-turn, turn);
    let ready = arena.cooldown_ticks[1] + 1.5 >= attack_period(arena.equipment[1].attack_speed);
    let preferred = match profile { 0 => 2.4, 1 => 2.65, 2 => 1.8, 3 => 2.2, 4 => 2.5, _ => 2.0 };
    let retreat = distance < preferred - 0.35 && (profile == 1 || profile == 4 || hard && !ready);
    let forward = if retreat { -1 } else if distance > preferred { 1 } else { 0 };
    let strafe = if distance < 4.0 && profile != 2 { flip } else { 0 };
    let jump = distance < 3.0 && arena.on_ground[1] && (profile == 3 || hard && profile == 5)
        && arena.cooldown_ticks[1] >= attack_period(arena.equipment[1].attack_speed) * 0.55;
    let waiting_for_crit = (profile == 3 || hard && profile == 5)
        && (jump || !arena.on_ground[1] && arena.vy[1] > 0.0);
    let attack = ready && distance <= 2.85 && wrap_yaw(yaw - arena.yaw[1]).abs() <= turn + 5.0
        && !waiting_for_crit && (hard || rng.uniform(0.0, 1.0) > 0.12);
    Action { forward, strafe, jump, sprint: forward > 0 && distance > 2.8 && !jump,
        sneak: false, attack, yaw_delta, pitch_delta }
}

fn advance_arenas(
    arenas: &mut [ArenaState],
    pool: &ThreadPool,
    geometry: ArenaGeometry,
    actions: &[Action],
    next_tick: u64,
    workers: usize,
    track_policy: bool,
) {
    if workers == 1 || arenas.len() < 64 {
        for (arena, pair) in arenas.iter_mut().zip(actions.chunks_exact(2)) {
            arena.simulate_tick([pair[0], pair[1]], geometry, next_tick, track_policy);
        }
    } else {
        pool.install(|| {
            arenas
                .par_iter_mut()
                .zip(actions.par_chunks_exact(2))
                .for_each(|(arena, pair)| {
                    arena.simulate_tick([pair[0], pair[1]], geometry, next_tick, track_policy);
                });
        });
    }
}

fn empty_arena(equipment: [Equipment; 2]) -> ArenaState {
    ArenaState {
        x: [0.0; 2],
        y: [0.0; 2],
        z: [0.0; 2],
        vx: [0.0; 2],
        vy: [0.0; 2],
        fall_distance: [0.0; 2],
        vz: [0.0; 2],
        yaw: [0.0; 2],
        pitch: [0.0; 2],
        health: [20.0; 2],
        equipment,
        cooldown_ticks: [0.0; 2],
        hurt_ticks: [0; 2],
        invulnerability_ticks: [0; 2],
        last_hurt_damage: [0.0; 2],
        on_ground: [true; 2],
        sprinting: [false; 2],
        sneaking: [false; 2],
        visible_delta: [[0.0; 3]; 2],
        last_attack_age: [20; 2],
        history: [[PolicyHistory::default(); POLICY_HISTORY]; 2],
        history_head: 0,
        events: [CombatEvent::default(); 2],
        observations: [[0.0; 32]; 2],
        rewards: [0.0; 2],
        terminated: false,
        tick: 0,
        theo_hitcd: 0,
        opponent_seed: 0,
    }
}

fn default_spawns() -> [Spawn; 2] {
    [
        Spawn {
            x: -1.5,
            y: 0.0,
            z: 0.0,
            yaw: 270.0,
            pitch: 0.0,
        },
        Spawn {
            x: 1.5,
            y: 0.0,
            z: 0.0,
            yaw: 90.0,
            pitch: 0.0,
        },
    ]
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        low + (high - low) * unit
    }
}

// Deterministic per-arena spawn pairs: mirrored positions on a random bearing
// through the arena centre, each fighter yawed at its opponent plus jitter.
fn seeded_spawns(seed: u64, arena_index: usize, geometry: ArenaGeometry) -> [Spawn; 2] {
    let mut rng = SplitMix64(
        seed ^ (arena_index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15),
    );
    let angle = rng.uniform(0.0, std::f64::consts::TAU);
    let (sin, cos) = angle.sin_cos();
    let max_radius = (geometry.half_width.min(geometry.half_depth) - PLAYER_WIDTH - 0.5).max(1.5);
    let radius = rng.uniform(1.5, max_radius);
    let ox = sin * radius;
    let oz = cos * radius;
    let jitter = |rng: &mut SplitMix64| rng.uniform(-18.0, 18.0) as f32;
    let yaw0 = (-ox).atan2(oz).to_degrees() as f32 + jitter(&mut rng);
    let yaw1 = ox.atan2(-oz).to_degrees() as f32 + jitter(&mut rng);
    [
        Spawn { x: -ox, y: 0.0, z: -oz, yaw: yaw0, pitch: 0.0 },
        Spawn { x: ox, y: 0.0, z: oz, yaw: yaw1, pitch: 0.0 },
    ]
}

fn make_pool(workers: usize) -> Result<ThreadPool, String> {
    if workers == 0 {
        return Err("worker count must be greater than zero".to_owned());
    }
    ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|error| error.to_string())
}

fn validate_geometry(geometry: ArenaGeometry) -> Result<(), String> {
    if !geometry.half_width.is_finite()
        || !geometry.half_depth.is_finite()
        || !geometry.floor_y.is_finite()
        || geometry.half_width <= PLAYER_WIDTH
        || geometry.half_depth <= PLAYER_WIDTH
    {
        return Err("arena dimensions must be finite and larger than a player".to_owned());
    }
    Ok(())
}

fn validate_spawn(spawn: Spawn) -> Result<(), String> {
    if !spawn.x.is_finite()
        || !spawn.y.is_finite()
        || !spawn.z.is_finite()
        || !spawn.yaw.is_finite()
        || !spawn.pitch.is_finite()
    {
        return Err("spawn coordinates and rotations must be finite".to_owned());
    }
    Ok(())
}

fn validate_equipment(equipment: Equipment) -> Result<(), String> {
    let values = [
        equipment.attack_damage,
        equipment.attack_speed,
        equipment.armor,
        equipment.toughness,
        equipment.knockback_resistance,
    ];
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
        || equipment.attack_speed == 0.0
        || equipment.knockback_resistance > 1.0
    {
        return Err("equipment attributes must be finite and non-negative; attack speed must be positive and knockback resistance at most one".to_owned());
    }
    Ok(())
}

fn attack_period(attack_speed: f64) -> f64 {
    ATTACK_COOLDOWN_TICKS / attack_speed
}

fn apply_armor(damage: f64, armor: f64, toughness: f64) -> f64 {
    let reduction = armor.min((armor - damage / (2.0 + toughness / 4.0)).max(armor * 0.2));
    let reduction = reduction.min(MAX_ARMOR_REDUCTION);
    damage * (1.0 - reduction / ARMOR_DAMAGE_DIVISOR)
}

fn ray_intersects_aabb(
    origin: [f64; 3],
    direction: [f64; 3],
    minimum: [f64; 3],
    maximum: [f64; 3],
    reach: f64,
) -> bool {
    let mut near = 0.0f64;
    let mut far = reach;
    for axis in 0..3 {
        if direction[axis].abs() < f64::EPSILON {
            if origin[axis] < minimum[axis] || origin[axis] > maximum[axis] {
                return false;
            }
            continue;
        }
        let inverse = 1.0 / direction[axis];
        let mut first = (minimum[axis] - origin[axis]) * inverse;
        let mut second = (maximum[axis] - origin[axis]) * inverse;
        if first > second {
            std::mem::swap(&mut first, &mut second);
        }
        near = near.max(first);
        far = far.min(second);
        if near > far {
            return false;
        }
    }
    far >= 0.0 && near <= reach
}

fn wrap_yaw(yaw: f32) -> f32 {
    let mut wrapped = yaw % 360.0;
    if wrapped >= 180.0 {
        wrapped -= 360.0;
    } else if wrapped < -180.0 {
        wrapped += 360.0;
    }
    wrapped
}

fn clamp_pitch(pitch: f32) -> f32 {
    pitch.clamp(-90.0, 90.0)
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyBytes;

    type ActionTuple = (i8, i8, bool, bool, bool, f32, f32);

    fn parse_actions(actions: Vec<ActionTuple>) -> PyResult<Vec<Action>> {
        actions
            .into_iter()
            .map(
                |(forward, strafe, jump, sprint, attack, yaw_delta, pitch_delta)| {
                    Action {
                        forward,
                        strafe,
                        jump,
                        sprint,
                        sneak: false,
                        attack,
                        yaw_delta,
                        pitch_delta,
                    }
                    .validate()
                    .map_err(PyValueError::new_err)
                },
            )
            .collect()
    }

    fn snapshots(simulator: &Simulator) -> Vec<Vec<f64>> {
        simulator
            .observations()
            .into_iter()
            .map(|observation| observation.to_vec())
            .collect()
    }

    #[pyclass(name = "Simulator")]
    pub struct PySimulator {
        inner: Simulator,
    }

    #[pymethods]
    impl PySimulator {
        #[new]
        #[pyo3(signature = (arenas=1, workers=4, arena_width=16.0, arena_depth=16.0))]
        fn new(
            arenas: usize,
            workers: usize,
            arena_width: f64,
            arena_depth: f64,
        ) -> PyResult<Self> {
            let geometry = ArenaGeometry {
                half_width: arena_width / 2.0,
                half_depth: arena_depth / 2.0,
                floor_y: 0.0,
            };
            Simulator::with_geometry(arenas, workers, geometry)
                .map(|inner| Self { inner })
                .map_err(PyValueError::new_err)
        }

        #[pyo3(signature = (seed=0, positions=None))]
        fn reset(
            &mut self,
            seed: u64,
            positions: Option<Vec<(f64, f64, f64, f32, f32)>>,
        ) -> PyResult<Vec<Vec<f64>>> {
            let spawns = positions.map(|positions| {
                positions
                    .into_iter()
                    .map(|(x, y, z, yaw, pitch)| Spawn {
                        x,
                        y,
                        z,
                        yaw,
                        pitch,
                    })
                    .collect::<Vec<_>>()
            });
            self.inner
                .reset(seed, spawns.as_deref())
                .map_err(PyValueError::new_err)?;
            Ok(snapshots(&self.inner))
        }

        #[pyo3(signature = (actions=None))]
        fn step(
            &mut self,
            actions: Option<Vec<ActionTuple>>,
        ) -> PyResult<(Vec<Vec<f64>>, Vec<f32>, Vec<bool>)> {
            if let Some(actions) = actions {
                let parsed = parse_actions(actions)?;
                self.inner.step(&parsed).map_err(PyValueError::new_err)?;
            } else {
                self.inner.step_replay().map_err(PyValueError::new_err)?;
            }
            Ok((
                snapshots(&self.inner),
                self.inner.rewards(),
                self.inner.terminated(),
            ))
        }

        fn step_batch(
            &mut self,
            action_batches: Vec<Vec<ActionTuple>>,
        ) -> PyResult<Vec<(Vec<Vec<f64>>, Vec<f32>, Vec<bool>)>> {
            let mut results = Vec::with_capacity(action_batches.len());
            for actions in action_batches {
                let parsed = parse_actions(actions)?;
                self.inner.step(&parsed).map_err(PyValueError::new_err)?;
                results.push((
                    snapshots(&self.inner),
                    self.inner.rewards(),
                    self.inner.terminated(),
                ));
            }
            Ok(results)
        }

        fn get_observations(&self) -> Vec<Vec<f64>> {
            snapshots(&self.inner)
        }

        fn get_rewards(&self) -> Vec<f32> {
            self.inner.rewards()
        }

        fn get_terminated(&self) -> Vec<bool> {
            self.inner.terminated()
        }

        fn get_trace_state(&self) -> Vec<Vec<f64>> {
            self.inner.trace_state()
        }

        fn get_last_actions(&self) -> Vec<ActionTuple> {
            self.inner
                .last_actions()
                .into_iter()
                .map(|action| {
                    (
                        action.forward,
                        action.strafe,
                        action.jump,
                        action.sprint,
                        action.attack,
                        action.yaw_delta,
                        action.pitch_delta,
                    )
                })
                .collect()
        }

        fn set_opponent(&mut self, opponent: &str) -> PyResult<()> {
            self.inner
                .set_opponent(opponent)
                .map_err(PyValueError::new_err)
        }

        fn set_policy_tracking(&mut self, enabled: bool) {
            self.inner.policy_tracking = enabled;
        }

        fn set_workers(&mut self, workers: usize) -> PyResult<()> {
            self.inner
                .set_workers(workers)
                .map_err(PyValueError::new_err)
        }

        fn set_equipment(
            &mut self,
            player_slot: usize,
            attack_damage: f64,
            attack_speed: f64,
            armor: f64,
            toughness: f64,
            knockback_resistance: f64,
        ) -> PyResult<()> {
            self.inner
                .set_equipment(
                    player_slot,
                    Equipment {
                        attack_damage,
                        attack_speed,
                        armor,
                        toughness,
                        knockback_resistance,
                    },
                )
                .map_err(PyValueError::new_err)
        }

        fn start_recording(&mut self, reserve_frames: usize) -> PyResult<()> {
            self.inner
                .start_recording(reserve_frames)
                .map_err(PyValueError::new_err)
        }

        fn get_replay(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
            self.inner
                .recorded_replay()
                .map(|bytes| PyBytes::new(py, &bytes).into_any().unbind())
                .map_err(PyValueError::new_err)
        }

        fn load_replay(&mut self, bytes: Vec<u8>) -> PyResult<usize> {
            self.inner
                .load_replay(&bytes)
                .map_err(PyValueError::new_err)
        }

        fn benchmark(&mut self, ticks: usize) -> PyResult<(f64, f64, usize)> {
            let actions = vec![Action::default(); self.inner.arena_count() * 2];
            let start = std::time::Instant::now();
            for _ in 0..ticks {
                self.inner.step(&actions).map_err(PyRuntimeError::new_err)?;
            }
            let elapsed = start.elapsed().as_secs_f64().max(f64::MIN_POSITIVE);
            let arena_ticks_per_second = ticks as f64 * self.inner.arena_count() as f64 / elapsed;
            let agent_steps_per_second = arena_ticks_per_second * 2.0;
            Ok((
                arena_ticks_per_second,
                agent_steps_per_second,
                self.inner.estimated_state_bytes(),
            ))
        }

        #[getter]
        fn arenas(&self) -> usize {
            self.inner.arena_count()
        }

        #[getter]
        fn workers(&self) -> usize {
            self.inner.workers()
        }

        #[getter]
        fn tick(&self) -> u64 {
            self.inner.tick_count()
        }
    }

    #[pymodule]
    fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<PySimulator>()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forward_action() -> Action {
        Action {
            forward: 1,
            ..Action::default()
        }
    }

    #[test]
    fn one_tick_updates_two_player_observations_and_allocates_no_new_state() {
        let mut simulator = Simulator::new(8, 1).unwrap();
        assert_eq!(simulator.observations()[0][0], -1.5);
        assert_eq!(simulator.observations()[0][8], 20.0);
        let before = simulator.estimated_state_bytes();
        let actions = vec![Action::default(); 16];
        simulator.step(&actions).unwrap();
        assert_eq!(simulator.observations().len(), 16);
        assert_eq!(simulator.rewards().len(), 16);
        assert_eq!(simulator.terminated().len(), 8);
        assert_eq!(simulator.estimated_state_bytes(), before);
    }

    #[test]
    fn forward_input_accelerates_and_sprinting_accelerates_more() {
        let mut walking = Simulator::new(1, 1).unwrap();
        let mut sprinting = Simulator::new(1, 1).unwrap();
        let mut walk_actions = [Action::default(); 2];
        let mut sprint_actions = walk_actions;
        walk_actions[0] = forward_action();
        sprint_actions[0] = Action {
            sprint: true,
            ..forward_action()
        };
        for _ in 0..8 {
            walking.step(&walk_actions).unwrap();
            sprinting.step(&sprint_actions).unwrap();
        }
        assert!(walking.arenas[0].z[0] > -0.01);
        assert!(sprinting.arenas[0].z[0] > walking.arenas[0].z[0]);
    }

    #[test]
    fn jump_reaches_expected_order_of_magnitude_on_flat_ground() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        let mut actions = [Action::default(); 2];
        actions[0].jump = true;
        let mut max_height: f64 = 0.0;
        for _ in 0..12 {
            simulator.step(&actions).unwrap();
            actions[0].jump = false;
            max_height = max_height.max(simulator.arenas[0].y[0]);
        }
        assert!((1.1..1.4).contains(&max_height));
    }

    #[test]
    fn critical_hit_requires_accumulated_fall_distance() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        let mut actions = [Action::default(); 2];
        actions[0].jump = true;
        simulator.step(&actions).unwrap();
        actions[0].jump = false;
        for _ in 0..5 {
            simulator.step(&actions).unwrap();
        }
        assert!(simulator.arenas[0].vy[0] < 0.0);
        assert_eq!(simulator.arenas[0].fall_distance[0], 0.0);
        assert!(!simulator.arenas[0].is_critical(0, 1.0));
        simulator.step(&actions).unwrap();
        assert!(simulator.arenas[0].fall_distance[0] > 0.0);
        assert!(simulator.arenas[0].is_critical(0, 1.0));
    }

    #[test]
    fn weak_attacks_work_and_repeated_clicks_reset_cooldown() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        let mut actions = [Action::default(); 2];
        actions[0].attack = true;
        simulator.step(&actions).unwrap();
        let health_after_first = simulator.arenas[0].health[1];
        assert!(health_after_first < 20.0);
        assert!(health_after_first > 18.0);
        for _ in 0..5 {
            simulator.step(&actions).unwrap();
        }
        assert_eq!(simulator.arenas[0].health[1], health_after_first);
        assert_eq!(simulator.arenas[0].cooldown_ticks[0], 0.0);
    }

    #[test]
    fn stronger_hit_inside_immunity_window_only_deals_excess() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        simulator.arenas[0].x = [-1.0, 1.0];
        let mut actions = [Action::default(); 2];
        actions[0].attack = true;
        simulator.step(&actions).unwrap();
        assert!(simulator.arenas[0].invulnerability_ticks[1] > 10);
        simulator.arenas[0].cooldown_ticks[0] = attack_period(1.6);
        simulator.step(&actions).unwrap();
        assert!((simulator.arenas[0].health[1] - 14.0).abs() < 1.0e-5);
    }

    #[test]
    fn terminal_arena_is_frozen_until_reset() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        simulator.arenas[0].x = [-1.0, 1.0];
        simulator.arenas[0].health[1] = 0.1;
        simulator.arenas[0].cooldown_ticks[0] = attack_period(1.6);
        let mut actions = [Action::default(); 2];
        actions[0].attack = true;
        simulator.step(&actions).unwrap();
        assert!(simulator.arenas[0].terminated);
        let health = simulator.arenas[0].health;
        let positions = simulator.arenas[0].x;
        simulator.step(&[Action { forward: 1, attack: true, ..Action::default() }, Action::default()]).unwrap();
        assert_eq!(simulator.arenas[0].health, health);
        assert_eq!(simulator.arenas[0].x, positions);
        assert_eq!(simulator.arenas[0].rewards, [0.0, 0.0]);
    }

    #[test]
    fn knockback_pushes_target_away_and_events_clear() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        simulator.arenas[0].x = [-1.0, 1.0];
        simulator.arenas[0].cooldown_ticks[0] = attack_period(1.6);
        let mut actions = [Action::default(); 2];
        actions[0].attack = true;
        simulator.step(&actions).unwrap();
        assert!(simulator.arenas[0].vx[1] > 0.0);
        assert!(simulator.arenas[0].events[0].hit);
        simulator.step(&[Action::default(); 2]).unwrap();
        assert_eq!(simulator.arenas[0].events[0].damage_dealt, 0.0);
        assert!(!simulator.arenas[0].events[0].hit);
    }

    #[test]
    fn seeded_reset_and_worker_count_preserve_deterministic_state() {
        let mut one_worker = Simulator::new(128, 1).unwrap();
        let mut four_workers = Simulator::new(128, 4).unwrap();
        one_worker.reset(42, None).unwrap();
        four_workers.reset(42, None).unwrap();
        let actions = vec![forward_action(); 256];
        for _ in 0..100 {
            one_worker.step(&actions).unwrap();
            four_workers.step(&actions).unwrap();
        }
        assert_eq!(one_worker.checksum(), four_workers.checksum());
    }

    #[test]
    fn replay_round_trips_valid_actions() {
        let mut simulator = Simulator::new(2, 1).unwrap();
        simulator.start_recording(2).unwrap();
        let actions = [
            forward_action(),
            Action::default(),
            Action::default(),
            Action::default(),
        ];
        simulator.step(&actions).unwrap();
        let replay = simulator.recorded_replay().unwrap();
        let mut other = Simulator::new(2, 2).unwrap();
        assert_eq!(other.load_replay(&replay).unwrap(), 1);
        other.step_replay().unwrap();
        assert_eq!(simulator.checksum(), other.checksum());
    }

    #[test]
    fn reference_chaser_uses_player_inputs_and_is_deterministic() {
        let mut one = Simulator::new(128, 1).unwrap();
        let mut four = Simulator::new(128, 4).unwrap();
        one.set_opponent("reference_chaser").unwrap();
        four.set_opponent("reference_chaser").unwrap();
        let actions = vec![Action::default(); 256];
        for _ in 0..50 {
            one.step(&actions).unwrap();
            four.step(&actions).unwrap();
        }
        assert_eq!(one.checksum(), four.checksum());
        assert!(one.arenas[0].x[1] < 1.5);
        assert!(one.set_opponent("theo_hard").is_err());
    }

    #[test]
    fn map14_hard_base_uses_documented_attack_and_movement_windows() {
        let mut arena = empty_arena([Equipment::default(); 2]);
        arena.reset(default_spawns(), [Equipment::default(); 2], 0.0);
        arena.x = [0.0, 2.5];
        arena.z = [0.0, 0.0];
        let first = theo_map14_hard_base_action(&mut arena);
        assert!(first.attack);
        assert_eq!(first.forward, 1);
        assert_eq!(arena.theo_hitcd, 11);
        for _ in 0..6 {
            let action = theo_map14_hard_base_action(&mut arena);
            assert!(!action.attack);
            assert_eq!(action.forward, 0);
        }
        let resume = theo_map14_hard_base_action(&mut arena);
        assert_eq!(resume.forward, 1);
        for _ in 0..3 {
            assert!(!theo_map14_hard_base_action(&mut arena).attack);
        }
        assert!(theo_map14_hard_base_action(&mut arena).attack);
        arena.x[1] = 2.0;
        assert!(theo_map14_hard_base_action(&mut arena).jump);
    }

    #[test]
    fn reconstructed_theo_policy_is_explicit_and_keeps_base_rules() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        simulator.set_opponent("theo_hard_reconstructed").unwrap();
        simulator.arenas[0].x = [0.0, 2.5];
        simulator.step(&[Action::default(); 2]).unwrap();
        assert!(simulator.arenas[0].events[1].hit);
        assert!(simulator.set_opponent("theo_hard").is_err());
    }

    #[test]
    fn varied_opponents_are_seeded_distinct_and_deterministic() {
        for policy in ["medium_varied", "hard_varied"] {
            let mut one = Simulator::new(128, 1).unwrap();
            let mut four = Simulator::new(128, 4).unwrap();
            one.set_opponent(policy).unwrap();
            four.set_opponent(policy).unwrap();
            one.reset(91, None).unwrap();
            four.reset(91, None).unwrap();
            assert_ne!(one.arenas[0].opponent_seed, one.arenas[1].opponent_seed);
            let actions = vec![Action::default(); 256];
            for _ in 0..100 {
                one.step(&actions).unwrap();
                four.step(&actions).unwrap();
            }
            assert_eq!(one.checksum(), four.checksum());
        }
    }

    #[test]
    fn rejects_invalid_world_configuration() {
        assert!(Simulator::new(0, 1).is_err());
        assert!(Simulator::new(1, 0).is_err());
        assert!(Simulator::with_geometry(
            1,
            1,
            ArenaGeometry {
                half_width: f64::NAN,
                half_depth: 1.0,
                floor_y: 0.0,
            }
        )
        .is_err());
    }
}
