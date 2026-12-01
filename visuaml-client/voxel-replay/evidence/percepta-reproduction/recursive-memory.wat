(module
  (import "env" "output_byte" (func $out (param i32)))
  (memory (export "memory") 1)
  (func $walk (param $n i32) (result i32) (local $address i32)
    local.get $n
    i32.eqz
    if (result i32)
      i32.const 3
      i32.load16_s
    else
      local.get $n
      i32.const 10
      i32.add
      local.tee $address
      local.get $n
      i32.const 8
      i32.sub
      i32.store8
      local.get $n
      i32.const 1
      i32.sub
      call $walk
      local.get $address
      i32.load8_s
      i32.add
    end)
  (func (export "compute")
    i32.const 3
    i32.const -513
    i32.store16
    i32.const 5
    call $walk
    call $out
    i32.const 11
    i32.load8_u
    call $out
    i32.const 3
    i32.load16_u
    i32.const 65023
    i32.eq
    call $out
    i32.const 4
    i32.load8_u
    call $out))
