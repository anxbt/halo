"""Automated unit tests for Rust code extraction, borrow-checker diagnostics, clippy audit, and grading."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rust_sandbox import (
    analyze_source_idioms,
    compare_outputs,
    detect_float_tolerance,
    extract_rust_source,
    grade_local_rust,
    parse_clippy_json,
    parse_rustc_diagnostics,
)


def test_extract_rust_source_prefers_rust_fence():
    text = (
        "Here is an example:\n```text\n1 2\n```\n"
        "Solution:\n```rust\n// YOUR CODE HERE\nfn main() { println!(\"ok\"); }\n```\n"
    )
    assert extract_rust_source(text) == 'fn main() { println!("ok"); }'
    assert extract_rust_source("No fenced code here") == ""


def test_idioms_strip_comments_and_strings():
    code = """
    // x.clone() unsafe
    fn main() {
        let s = "foo.clone() unsafe";
        let a = vec![1, 2];
        let b = a.clone();
        unsafe { println!("{:?} {}", b, s); }
    }
    """
    idioms = analyze_source_idioms(code)
    assert idioms["clone_count"] == 1
    assert idioms["unsafe_block_count"] == 1
    assert idioms["loc"] == 6
    assert idioms["clone_per_100_loc"] > 0


def test_float_tolerance_and_token_comparison():
    assert detect_float_tolerance("Absolute or relative error does not exceed 10^-9.") == 1e-6
    assert detect_float_tolerance("Error within 10^-4 is accepted.") == 1e-4
    assert compare_outputs("3.1415926", "3.1415927", 1e-6)
    assert not compare_outputs("5", "5.0000001", 1e-6)
    assert compare_outputs("1  2\n3\n", "1 2 3", 1e-6)


def test_local_rust_pass_wrong_borrow_and_clippy():
    good = """
use std::io::{self, Read};
fn main() {
    let mut s = String::new();
    io::stdin().read_to_string(&mut s).unwrap();
    let mut it = s.split_whitespace();
    let a: i64 = it.next().unwrap().parse().unwrap();
    let b: i64 = it.next().unwrap().parse().unwrap();
    println!("{}", a + b);
}
"""
    tests = [{"input": "2 3\n", "output": "5\n"}, {"input": "-10 25\n", "output": "15\n"}]
    res = grade_local_rust(good, tests, run_clippy=True)
    assert res.compiled and res.all_passed and res.status == "pass"
    assert res.passed == 2 and not res.has_borrow_checker_error

    wrong = 'fn main() { println!("999"); }'
    res_wrong = grade_local_rust(wrong, tests, run_clippy=False)
    assert res_wrong.compiled and not res_wrong.all_passed and res_wrong.status == "wrong_answer"

    # Deliberate E0382 (use of moved value) + E0502 (mutable & immutable borrow conflict).
    borrow_bug = """
fn main() {
    let s = String::from("hi");
    let t = s;
    println!("{} {}", s, t);
    let mut v = vec![1, 2, 3];
    let r = &v[0];
    v.push(4);
    println!("{}", r);
}
"""
    res_borrow = grade_local_rust(borrow_bug, tests, run_clippy=False)
    assert not res_borrow.compiled and res_borrow.status == "compile_error"
    assert res_borrow.has_borrow_checker_error
    assert "E0382" in res_borrow.borrow_checker_error_codes
    assert "E0502" in res_borrow.borrow_checker_error_codes

    # Deliberate TLE.
    tle = "fn main() { loop {} }"
    res_tle = grade_local_rust(tle, [{"input": "", "output": ""}], run_timeout=1.0, run_clippy=False)
    assert res_tle.compiled and res_tle.status == "tle"

    # Deliberate redundant clone (clone_on_copy).
    clone_spam = """
fn main() {
    let x: i32 = 42;
    let y = x.clone();
    println!("{}", y);
}
"""
    res_clone = grade_local_rust(clone_spam, [{"input": "", "output": "42\n"}], run_clippy=True)
    assert res_clone.compiled and res_clone.all_passed
    assert res_clone.clone_count == 1
    if res_clone.clippy_ran:
        assert res_clone.clippy_warnings >= 1
        assert res_clone.clippy_redundant_clone_count >= 1


def test_parse_rustc_and_clippy_helpers():
    diag = parse_rustc_diagnostics("error[E0382]: borrow of moved value\nerror[E0308]: mismatched types\n")
    assert diag["borrow_checker_error_codes"] == ["E0382"]
    assert diag["type_trait_error_count"] == 1
    clippy_sample = '{"level":"warning","code":{"code":"clippy::redundant_clone"}}\n'
    cp = parse_clippy_json(clippy_sample)
    assert cp["clippy_warnings"] == 1 and cp["clippy_redundant_clone_count"] == 1
