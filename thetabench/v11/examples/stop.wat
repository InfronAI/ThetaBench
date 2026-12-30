(module
  (memory (export "memory") 1 1)
  (func (export "choose") (param $stage i32) (param $width i32) (result i32)
    (if (i32.ne (local.get $width) (i32.const 40)) (then unreachable))
    (i32.const 7)))
