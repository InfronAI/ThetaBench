(module
  (memory (export "memory") 1)
  (func (export "choose") (param $stage i32) (param $width i32) (result i32)
    ;; Stages 2 and 5, if a query is available.
    (if (i32.and
          (i32.or (i32.eq (local.get $stage) (i32.const 1))
                  (i32.eq (local.get $stage) (i32.const 4)))
          (i32.and (f32.gt (f32.load (i32.const 8)) (f32.const 0))
                   (f32.eq (f32.load (i32.const 16)) (f32.const 0))))
        (then (return (i32.const 2))))
    ;; Undo for a loss spike or large relative L2 displacement.
    (i32.or (f32.gt (f32.load (i32.const 44)) (f32.const 0.05))
            (i32.or (f32.gt (f32.load (i32.const 84)) (f32.const 0.75))
                    (f32.gt (f32.load (i32.const 88)) (f32.const 0.5))))))
