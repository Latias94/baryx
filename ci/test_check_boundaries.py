"""Regression fixtures for the Rust source gates. Run with python -m unittest ci/test_check_boundaries.py."""

import re
import textwrap
import unittest

from ci import check_boundaries as gates


def production(source):
    return gates._strip_cfg_test_items(gates.sanitize_rust(textwrap.dedent(source).strip()))


class TestRustItems(unittest.TestCase):
    def test_terrain_field_preserves_following_impl(self):
        path = gates.ROOT / "crates/baryx-geom3d/src/heightfield/blocks.rs"
        source = path.read_text(encoding="utf-8")
        code = gates._strip_cfg_test_items(gates.sanitize_rust(source))
        self.assertNotIn("refits: u64", code)
        self.assertIn("impl TerrainBvh4", code)
        self.assertEqual(code.index("fn try_build_sah"), source.index("fn try_build_sah"))
        self.assertEqual(code.count("\n"), source.count("\n"))

    def test_struct_enum_and_tuple_boundaries(self):
        code = production("""
            struct T { #[cfg(test)] a: Result<(u8,u8), [u8; 2]>, b: u32, #[cfg(test)] c: u64 }
            enum E { #[cfg(test)] A(u32, u32), B, #[cfg(test)] C }
            struct Tuple(u32, #[cfg(test)] u64);
            impl T { fn live() {} }
        """)
        self.assertEqual(re.sub(r"[\s,]+", "", code),
                         "structT{b:u32}enumE{B}structTuple(u32);implT{fnlive(){}}")

    def test_sibling_attributes_and_optional_tests(self):
        code = production("""
            #[cfg(all(test, feature = "foo"))] #[allow(dead_code)]
            fn test_only<T, U>() where T: Trait, U: Trait {}
            #[cfg(not(test))] fn live() {}
            #[cfg(any(test, feature = "foo"))] fn optional() {}
        """)
        self.assertNotIn("test_only", code)
        self.assertIn("fn live", code)
        self.assertIn("fn optional", code)


class TestSimdClosures(unittest.TestCase):
    def check(self, source, *expected, path="fixture.rs"):
        errors = []
        gates.check_simd_closures(production(source), path, errors)
        self.assertEqual(len(errors), len(expected), errors)
        for err, (line, rule) in zip(errors, expected):
            self.assertTrue(err.startswith(f"[SIMD_CLOSURE] {path}:{line}: SIMD{rule:03d} "), err)

    def test_initializer_comparison_stops_at_item_boundary(self):
        self.check("""
            #[cfg(test)] const SMALL: bool = SIZE < 8;
            impl SimdDispatch for Live {
                fn call<S: Simd>(self, s: S) {
                    let f = || s.neg(x);
                }
            }
            const BIG: bool = SIZE > 16;
        """, (3, 1), (4, 2))

    def test_static_initializer_with_turbofish_and_comparison(self):
        self.check("""
            #[cfg(test)] static CHECK: bool = cmp::<A, B>() < LIMIT;
            impl SimdDispatch for Next { fn call() {} }
            const END: bool = SIZE > 16;
        """, (2, 1))

    def test_qualified_bounds_and_shadowed_callback_parameters(self):
        self.check("""
            fn math<T>(device: T) where T: core::marker::Copy + Send + verim::simd::Simd {
                let engine = &device;
                let x = engine.splat_f32(0.);
                let op = |x| -x;
                scalars.map(op);
                let (x, (k, z)) = (0, (device.bitmask(mask), x));
                let a = || z;
                let b = || (x, k);
                { let engine = 2; let e = || engine; }
                let c = || engine;
            }
        """, (7, 2), (10, 2))

    def test_adapter_receivers_and_named_callbacks(self):
        self.check("""
            fn read_lambdas<S: Simd>(&self, s: S) -> [X<S>; 4] { todo!() }
            fn f<S: Simd>(s: S) {
                let xs = c.read_lambdas(s);
                let op = |x| -x;
                c.read_lambdas(s).map(|x| -x);
                (xs).map(|x| -x);
                xs.map(op);
                c.read_lambdas(s).each_ref().map(op);
                (numbers).map(op);
                c.read_scalars(s).map(|x| -x);
                xs.to_array().map(op);
            }
        """, (5, 3), (6, 3), (7, 3), (8, 3))

    def test_backend_aliases_and_positional_bindings(self):
        self.check("""
            fn f<T>(s: T, token: T) where T: Copy + verim::simd::Simd {
                let backend = s;
                let f = || backend.splat_f32(0.);
                let g = || token;
                let (x, k) = (s.splat_f32(0.), s.bitmask(mask));
                let a = || x;
                let b = || k;
                let (x, k) = (s.splat_f32(0.), 1u32);
                let c = || k;
                let [v, n] = [backend.splat_f32(0.), 1u32];
                let d = || v;
                let e = || n;
                { let backend = 1; let x = 0; let f = || backend + x; }
                let h = || backend;
                let y = s.splat_f32(s.bitmask(mask) as f32);
                let j = || y;
            }
        """, (3, 2), (4, 2), (6, 2), (11, 2), (14, 2), (16, 2))

    def test_borrowed_callbacks(self):
        self.check("""
            fn wide<S: Simd>(s: S) {
                let mut cb = |_,_,_| {};
                visit_contacts(a, &mut |_,_,_| {});
                visit_contacts(a, &mut cb);
                visit_contacts(a, (&mut (cb)));
                visit_contacts(a, &mut #[inline(always)] |_,_,_| {});
                unrelated(a, &mut |_,_,_| {});
            }
        """, (3, 4), (4, 4), (5, 4))

    def test_test_functions_and_modules_are_ignored(self):
        self.check("""
            #[test] #[should_panic]
            fn finish() { impl SimdDispatch for Finish { fn call<S: Simd>(self, s: S) {} } }
            #[cfg(test)] mod tests { impl SimdDispatch for Test { fn call() {} } }
            impl SimdDispatch for Live { fn call() {} }
        """, (4, 1))

    def test_dispatch_attribute_is_local_to_call(self):
        for trait in ("SimdDispatch", "Simd64Kernel"):
            with self.subTest(trait=trait):
                self.check("""
                    impl<'a, F: Fn(&'a T) -> Option<Y>>
                        crate::simd::TRAIT for Kernel<'a, F> where F: Copy {
                        #[inline(always)] fn other() {}
                        #[inline] fn call(self) {}
                    }
                """.replace("TRAIT", trait), (4, 1))

    def test_df48c09_run_contact_pass(self):
        self.check("""
            fn solve<S: Simd>(s: S) {
                run_contact_pass(batch, &mut state, &mut fixed, zero,
                    |c, body, fixed, static_a| {
                        if static_a { patch_warm(s, c, &mut StaticSideA, body); }
                    });
            }
        """, (3, 2))

    def test_aeea5b6_sat_captures(self):
        self.check("""
            fn sat<S: verim::simd::Simd>(s: S) {
                let splat = |v| s.splat_f32(v);
                let dot = |x, y| s.mul(x, y);
                let mut project = move |i: usize| { dot(splat(a[i]), splat(b[i])) };
            }
        """, (2, 2), (3, 2), (4, 2))

    def test_aeea5b6_sequential_inside_traversal(self):
        self.check("""
            impl SimdDispatch for Contacts {
                #[inline(always)] fn call<S: Simd>(self, s: S) {
                    visit_contacts(slice, a, b, #[inline(always)] |batch, a, b| {
                        let sequential = || s.max(s.neg(old), s.mul(x, y));
                        values.map(#[inline(always)] |p| p.lambda.read(s));
                    });
                }
            }
        """, (4, 2), (5, 3))

    def test_anchor_kernel(self):
        self.check("""
            impl SimdDispatch for AnchorKernel<'_> {
                #[inline(always)] fn call<S: Simd>(self, s: S) {
                    let load = |v: &[f32; WIDE]| s.load_f32s(&v[off..]);
                    let endpoint = |body: &AnchorInputs| (load(&body.cos), load(&body.sin));
                }
            }
        """, (3, 2), (4, 2))

    def test_contact_kernel_inline_array_map(self):
        self.check("""
            fn patch_finish<S: Simd>(s: S) {
                let lambda = c.points.each_ref().map(
                    #[inline(always)]
                    |p| p.lambda.read(s),
                );
                let values = lambda.map(#[inline(always)] |l| l.lanes::<W>());
            }
        """, (4, 3), (6, 3))

    def test_adapters_even_when_inline(self):
        for call in ("xs.map(", "xs.then(", "xs.and_then(", "xs.map_or(None, ", "xs.any(",
                     "xs.all(", "xs.fold(init::<A, B>(), ", "xs.for_each(", "core::array::from_fn::<_, W, _>("):
            with self.subTest(call=call):
                self.check("fn f<S: Simd>(s: S) { " + call + "#[inline(always)] move |v| s.neg(v)); }", (1, 3))

    def test_named_adapter(self):
        self.check("""
            fn f<S: Simd>(s: S) {
                let lanes = #[inline(always)] |v| v.lanes::<W>();
                let values = [x, y].map(lanes);
            }
        """, (3, 3))

    def test_all_traversals_require_both_annotations(self):
        for name in ("visit_contacts", "visit_wide", "for_each_batch_io", "for_each_batch_b_only_io", "for_each_batch"):
            with self.subTest(name=name):
                self.check("""
                    fn NAME(f: impl FnMut()) {}
                    fn wide<S: Simd>(s: S) { NAME(|| {}); }
                """.replace("NAME", name), (1, 4), (2, 4))
                self.check("""
                    #[inline(always)] pub(crate) fn NAME(f: impl FnMut()) {}
                    fn wide<S: Simd>(s: S) { slice.NAME(#[inline(always)] |v| s.neg(v)); }
                """.replace("NAME", name))

    def test_scalar_bvh_is_not_solver_traversal(self):
        self.check("#[cold] fn visit_wide<const N: usize>(x: [f64; N]) {}",
                   path="crates/baryx-foundation/src/bvh/slab.rs")

    def test_target_feature_and_qualified_where_bounds(self):
        self.check("""
            #[target_feature(enable = "avx2")]
            unsafe fn run(simd: Token) { let op = || simd.sqrt(x); }
            fn f<T, U>(s: T) where U: Fn(A) -> B,
                T: Copy + verim::simd::Simd,
            { let op = || s.abs(x); }
            impl<
                S: crate::simd::Simd,
            > Packet<S> { fn go(&self, v: V<S>) { let op = || v.x; } }
            impl<S> X<S> where S: Simd { fn go(&self, s: S) { let op = || s.sub(x, y); } }
        """, (2, 2), (5, 2), (8, 2), (9, 2))

    def test_only_vector_type_in_parameters(self):
        for ty in ("S::F32s", "S::U32s", "S::Mask", "X<S>", "V<S>", "M<S>", "FullMass<S>", "IsoMass<S>"):
            with self.subTest(ty=ty):
                self.check("fn f<S: Simd>() { let op = |v: " + ty + "| v; }", (1, 2))

    def test_vector_alias_and_shadowing(self):
        self.check("""
            fn f<S: Simd>(s: S) {
                let z = X::splat(s, 0.);
                let (a, b) = (z, z);
                { let a = 1; xs.map(|i| i + a); }
                let op = || a + b;
                xs.map(|i| op() + i);
            }
        """, (5, 2), (6, 3))

    def test_scalar_gathers_and_balanced_expressions(self):
        self.check("""
            fn solve<S: Simd>(s: S) {
                let mask = X::load::<W>(s, |i| u8::from(changed[i]) as f32).gt(X::splat(s, 0.));
                let positions = tet.vertices.map(|i| self.x[i]);
                let values = state.v.lanes::<W>();
                let v = V::load::<W>(s, |i| values[i]);
                let packet = combine(|i| (data[i], foo::<A, B>(i)), s.splat_f32(1.));
                let ok = active || simd.any_true(mask);
                let flags = x | y;
            }
        """)

    def test_fixed_width_and_similar_names(self):
        self.check("""
            impl Simd4Dispatch for Fixed { fn call<S: Simd4>(self, s: S) { xs.map(|x| s.neg(x)); } }
            fn four<S: crate::simd::Simd4Ext>(s: S) { let op = || s.sqrt(x); }
            fn scalar(s: SimdLevel, mode: SimdMode, b: SimdContactBatch2d) { xs.map(|v| s.f(v)); }
            fn regular<S: Simd>(s: S) {
                fn nested<S: Simd4>(s: S) { xs.map(|v| s.neg(v)); }
            }
        """)

    def test_comments_and_literals_do_not_change_lines(self):
        self.check('''
            // impl SimdDispatch for Fake { fn call() {} }
            fn f<S: Simd>(s: S) {
                /* outer /* } */ |v| s.neg(v) */
                let text = r#"|p| p.read(s) }"#;
                let ch = '|';
                let bad = || s.neg(v);
            }
        ''', (6, 2))

    def test_removed_inline_attribute_cannot_leak_to_call(self):
        self.check("""
            impl SimdDispatch for K {
                #[inline(always)] #[cfg(test)] fn helper() {}
                fn call(self) {}
            }
        """, (3, 1))

    def test_wide_impl_receiver_and_renamed_token(self):
        self.check("""
            impl<S: Simd> X<S> {
                fn neg(self) { let f = || -self; }
            }
            fn math<T: verim::simd::Simd>(backend: T) {
                let f = || backend.neg(v);
            }
        """, (2, 2), (5, 2))

    def test_nested_branches_and_scalar_shadowing(self):
        self.check("""
            fn math<S: Simd>(s: S) {
                let z = s.splat_f32(0.0);
                xs.map(|z| z + 1.0);
                xs.map(|s| s + 1.0);
                let f = || if ok { 0 } else { s.bitmask(mask) };
                xs.map((#[inline(always)] |v| s.abs(v)));
            }
        """, (5, 2), (6, 3))

    def test_named_traversal_callbacks(self):
        self.check("""
            fn math<S: Simd>(s: S) {
                let plain = |batch| visit(batch);
                let annotated = #[inline(always)] |batch| visit(batch, s);
                visit_contacts(slice, plain);
                visit_contacts(slice, annotated);
            }
        """, (4, 4))

    def test_vector_adapter_receiver(self):
        self.check("""
            fn f<S: Simd>(s: S, xs: [X<S>; 4]) {
                let v = c.n.read(s);
                let f = || v;
                xs.map(#[inline(always)] |x| -x);
            }
        """, (3, 2), (4, 3))
