#![no_std]

// Two i32 words per instruction. The host writes the scratch buffer.
const LIMIT: usize = 64;
static mut PROGRAM: [i32; 2 * LIMIT] = [0; 2 * LIMIT];
static mut BOOST: i32 = 1_000_000;
static mut REVISION: i32 = 0;

const DAY: i32 = 1;
const DAYS: i32 = 2;
const SCOPE: i32 = 3;
const AUTHORITY: i32 = 4;
const BOOL: i32 = 5;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo<'_>) -> ! {
    core::arch::wasm32::unreachable()
}

#[no_mangle]
pub extern "C" fn scratch() -> *mut i32 {
    core::ptr::addr_of_mut!(PROGRAM).cast()
}

#[no_mangle]
pub extern "C" fn revision() -> i32 {
    unsafe { REVISION }
}

#[no_mangle]
pub extern "C" fn boost() -> i32 {
    unsafe { BOOST }
}

#[no_mangle]
pub extern "C" fn install_weight(kind: i32, value: i32, base_revision: i32) -> i32 {
    unsafe {
        if base_revision != REVISION || REVISION == i32::MAX {
            return 1;
        }
        if kind != DAYS {
            return 2;
        }
        if !matches!(value, 0 | 60 | 1_000_000) {
            return 3;
        }
        BOOST = value;
        REVISION += 1;
    }
    0
}

#[derive(Clone, Copy)]
struct Slot {
    kind: i32,
    value: i32,
}

fn failure(code: i32, index: usize) -> i64 {
    ((code as i64) << 32) | index as i64
}

fn walk(count: i32, expected: i32, inputs: [i32; 5], execute: bool) -> i64 {
    if count <= 0 || count > LIMIT as i32 {
        return failure(1, 0);
    }
    let mut stack = [Slot { kind: 0, value: 0 }; LIMIT];
    let mut size = 0;
    for i in 0..count as usize {
        let base = scratch();
        let (op, arg) = unsafe { (*base.add(2 * i), *base.add(2 * i + 1)) };
        let result = match op {
            1..=5 => Slot {
                kind: if op <= 3 { DAY } else if op == 4 { SCOPE } else { AUTHORITY },
                value: inputs[(op - 1) as usize],
            },
            6 => Slot { kind: DAYS, value: boost() },
            7 => Slot { kind: DAYS, value: arg },
            8 => Slot { kind: SCOPE, value: 2 },
            9 => Slot { kind: SCOPE, value: 0 },
            10 => Slot { kind: AUTHORITY, value: 1 },
            20..=25 => {
                if size < 2 {
                    return failure(2, i);
                }
                let a = stack[size - 2];
                let b = stack[size - 1];
                size -= 2;
                let kind = match op {
                    20 | 21 if a.kind == b.kind => BOOL,
                    22 | 23 if a.kind == b.kind && matches!(a.kind, DAY | DAYS) => BOOL,
                    24 if a.kind == DAY && b.kind == DAYS => DAY,
                    24 if a.kind == DAYS && b.kind == DAYS => DAYS,
                    25 if a.kind == BOOL && b.kind == BOOL => BOOL,
                    _ => return failure(3, i),
                };
                let value = if execute {
                    match op {
                        20 => i32::from(a.value == b.value),
                        21 => i32::from(a.value != b.value),
                        22 => i32::from(a.value < b.value),
                        23 => i32::from(a.value <= b.value),
                        24 => match a.value.checked_add(b.value) {
                            Some(value) => value,
                            None => return failure(6, i),
                        },
                        _ => a.value & b.value,
                    }
                } else {
                    0
                };
                Slot { kind, value }
            }
            26 => {
                if size < 3 {
                    return failure(2, i);
                }
                let condition = stack[size - 3];
                let yes = stack[size - 2];
                let no = stack[size - 1];
                size -= 3;
                if condition.kind != BOOL || yes.kind != no.kind {
                    return failure(3, i);
                }
                if condition.value != 0 { yes } else { no }
            }
            _ => return failure(4, i),
        };
        stack[size] = result;
        size += 1;
    }
    if size != 1 || stack[0].kind != expected {
        return failure(5, count as usize);
    }
    stack[0].value as u32 as i64
}

#[no_mangle]
pub extern "C" fn check(count: i32, expected: i32) -> i64 {
    walk(count, expected, [0; 5], false)
}

#[no_mangle]
pub extern "C" fn evaluate(
    count: i32, expected: i32, start: i32, expiry: i32, asof: i32, scope: i32, binding: i32,
) -> i64 {
    let checked = check(count, expected);
    if checked >> 32 != 0 {
        return checked;
    }
    if !matches!(scope, 0..=2) || !matches!(binding, 0..=1) {
        return failure(7, 0);
    }
    walk(count, expected, [start, expiry, asof, scope, binding], true)
}
