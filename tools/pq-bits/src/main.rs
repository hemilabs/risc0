// Copyright 2026 RISC Zero, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! ```text
//! pq-bits          the inputs, every figure (0.1 bit, nearest), the end-to-end minima, the label
//! pq-bits check    the CI gate (exit 1 on any failure; see pq_bits::check)
//! pq-bits label    the label text
//! pq-bits pins     the current constants and figures as the pin tables
//! pq-bits terms    every error term of every instance, in bits
//! ```

use std::process::ExitCode;

use pq_bits::check;

fn main() -> ExitCode {
    let arg = std::env::args().nth(1);
    let out = match arg.as_deref() {
        None | Some("report") => check::report(),
        Some("label") => {
            check::Summary::new().map(|s| check::label_text(&s.label_numbers()) + "\n")
        }
        Some("pins") => check::pins(),
        Some("terms") => check::terms_table(),
        Some("check") => {
            let fails = check::run();
            if fails.is_empty() {
                println!("pq-bits check: ok");
                return ExitCode::SUCCESS;
            }
            for f in &fails {
                eprintln!("pq-bits check: {f}");
            }
            return ExitCode::FAILURE;
        }
        Some(other) => {
            eprintln!("usage: pq-bits [report|check|label|pins|terms] (unknown `{other}`)");
            return ExitCode::from(2);
        }
    };
    match out {
        Ok(s) => {
            print!("{s}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("pq-bits: {e}");
            ExitCode::FAILURE
        }
    }
}
