use _native::{Action, Simulator, Spawn};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use sysinfo::{get_current_pid, ProcessesToUpdate, System as SysSystem};

struct CountingAllocator;
static ALLOCATION_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATION_CALLS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, size)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let ticks = arguments
        .iter()
        .find_map(|value| value.parse::<usize>().ok())
        .unwrap_or(500);
    let idle = arguments.iter().any(|value| value == "--idle");
    println!(
        "NthPvP benchmark | {} workload | at least {} ticks and 250 ms/measurement",
        if idle { "idle" } else { "combat" },
        ticks
    );
    println!(
        "{:>6} {:>7} {:>9} {:>13} {:>13} {:>10} {:>9} {:>12} {:>12} {:>18}",
        "arenas",
        "workers",
        "ticks",
        "arena-ticks/s",
        "agent-steps/s",
        "x vanilla",
        "CPU %",
        "state bytes",
        "alloc calls",
        "checksum"
    );

    for arenas in [1, 10, 100, 250, 500, 1000] {
        for workers in [1, 2, 4, 8] {
            let mut simulator = Simulator::new(arenas, workers)?;
            let mut actions = vec![Action::default(); arenas * 2];
            let mut combat_spawns = Vec::with_capacity(arenas * 2);
            for _ in 0..arenas {
                combat_spawns.push(Spawn {
                    x: -1.0,
                    y: 0.0,
                    z: 0.0,
                    yaw: -90.0,
                    pitch: 0.0,
                });
                combat_spawns.push(Spawn {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                    yaw: 90.0,
                    pitch: 0.0,
                });
            }
            let mut tick_index = 0usize;
            for _ in 0..20 {
                run_tick(
                    &mut simulator,
                    &mut actions,
                    &combat_spawns,
                    tick_index,
                    idle,
                )?;
                tick_index += 1;
            }
            let mut system = SysSystem::new();
            let pid = get_current_pid().ok();
            if let Some(pid) = pid {
                system.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
            }
            let cpu_start = pid
                .and_then(|id| system.process(id))
                .map(|p| p.accumulated_cpu_time());
            let before_allocations = ALLOCATION_CALLS.load(Ordering::Relaxed);
            let start = Instant::now();
            let mut measured_ticks = 0usize;
            loop {
                for _ in 0..ticks.max(1) {
                    run_tick(
                        &mut simulator,
                        &mut actions,
                        &combat_spawns,
                        tick_index,
                        idle,
                    )?;
                    tick_index += 1;
                }
                measured_ticks += ticks.max(1);
                if start.elapsed().as_millis() >= 250 {
                    break;
                }
            }
            let elapsed = start.elapsed().as_secs_f64().max(f64::MIN_POSITIVE);
            let after_allocations = ALLOCATION_CALLS.load(Ordering::Relaxed);
            let arena_ticks_per_second = measured_ticks as f64 * arenas as f64 / elapsed;
            let agent_steps_per_second = arena_ticks_per_second * 2.0;
            let memory = simulator.estimated_state_bytes();
            let checksum = simulator.checksum();
            if let Some(pid) = pid {
                system.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
                let process = system.process(pid);
                let rss = process.map_or(0, |process| process.memory());
                let cpu_end = process.map(|process| process.accumulated_cpu_time());
                let cpu_percent = match (cpu_start, cpu_end) {
                    (Some(a), Some(b)) => {
                        100.0 * (b.saturating_sub(a)) as f64
                            / (elapsed
                                * std::thread::available_parallelism()?.get() as f64
                                * 1000.0)
                    }
                    _ => 0.0,
                };
                println!(
                    "{:>6} {:>7} {:>9} {:>13.0} {:>13.0} {:>10.1} {:>9.1} {:>12} {:>12} {:>18x}  RSS={} bytes",
                    arenas,
                    workers,
                    measured_ticks,
                    arena_ticks_per_second,
                    agent_steps_per_second,
                    arena_ticks_per_second / 20.0,
                    cpu_percent,
                    memory,
                    after_allocations - before_allocations,
                    checksum,
                    rss
                );
            } else {
                println!(
                    "{:>6} {:>7} {:>9} {:>13.0} {:>13.0} {:>10.1} {:>9} {:>12} {:>12} {:>18x}  RSS=unavailable",
                    arenas,
                    workers,
                    measured_ticks,
                    arena_ticks_per_second,
                    agent_steps_per_second,
                    arena_ticks_per_second / 20.0,
                    "n/a",
                    memory,
                    after_allocations - before_allocations,
                    checksum
                );
            }
        }
    }
    Ok(())
}

fn run_tick(
    simulator: &mut Simulator,
    actions: &mut [Action],
    combat_spawns: &[Spawn],
    tick: usize,
    idle: bool,
) -> Result<(), String> {
    if !idle {
        let phase = tick % 40;
        if phase == 0 {
            simulator.reset(7, Some(combat_spawns))?;
        }
        let action = Action {
            forward: if (16..34).contains(&phase) { 1 } else { 0 },
            strafe: if (24..32).contains(&phase) { 1 } else { 0 },
            jump: phase == 21,
            sprint: (16..34).contains(&phase),
            sneak: false,
            attack: phase == 13 || phase == 30,
            yaw_delta: 0.0,
            pitch_delta: 0.0,
        };
        actions.fill(action);
    }
    simulator.step(actions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combat_benchmark_exercises_real_hits() {
        let mut simulator = Simulator::new(1, 1).unwrap();
        let mut actions = [Action::default(); 2];
        let spawns = [
            Spawn {
                x: -1.0,
                y: 0.0,
                z: 0.0,
                yaw: -90.0,
                pitch: 0.0,
            },
            Spawn {
                x: 1.0,
                y: 0.0,
                z: 0.0,
                yaw: 90.0,
                pitch: 0.0,
            },
        ];
        for tick in 0..14 {
            run_tick(&mut simulator, &mut actions, &spawns, tick, false).unwrap();
        }
        let observations = simulator.observations();
        assert!(observations[0][8] < 20.0);
        assert!(observations[1][8] < 20.0);
    }
}
