use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use jmteb_rust::error::Result;
use jmteb_rust::{Loader, Task, fetch};

/// Returns early with an error built from a format string.
macro_rules! bail {
    ($($arg:tt)*) => {
        return Err(jmteb_rust::Error::new(format!($($arg)*)))
    };
}

#[derive(Parser)]
#[command(
    name = "jmteb-rust",
    version,
    about = "The JMTEB retrieval tasks as data"
)]
struct Cli {
    /// The cache folder (default: JMTEB_RUST_CACHE, or the cache folder of the user).
    #[arg(long, global = true)]
    cache_dir: Option<PathBuf>,
    /// Use only the cache; never download.
    #[arg(long, global = true)]
    offline: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List the tasks, their data and their published values.
    Tasks {
        /// Print the definitions as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Download the files of tasks into the cache and check their hashes and counts.
    Fetch {
        /// Task names; none with --all.
        tasks: Vec<String>,
        /// Every task.
        #[arg(long, conflicts_with = "tasks")]
        all: bool,
        /// Only this split (default: every split of the task).
        #[arg(long)]
        split: Option<String>,
    },
    /// Write a split in the BEIR layout: corpus.jsonl, queries.jsonl, qrels/<split>.tsv and
    /// jmteb.json.
    Export {
        task: String,
        /// The split (default: test).
        #[arg(long, default_value = "test")]
        split: String,
        /// The folder to write; it must be empty or not exist.
        #[arg(long)]
        output: PathBuf,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    let tasks = jmteb_rust::tasks();
    let loader = || -> Result<Loader> {
        Ok(Loader::with_cache(fetch::cache_dir(cli.cache_dir.as_deref())?).offline(cli.offline))
    };
    match &cli.command {
        Command::Tasks { json } => {
            if *json {
                println!("{}", serde_json::to_string_pretty(&tasks)?);
            } else {
                print_tasks(&tasks);
            }
            Ok(())
        }
        Command::Fetch {
            tasks: names,
            all,
            split,
        } => {
            let selected: Vec<&Task> = if *all {
                tasks.iter().collect()
            } else if names.is_empty() {
                bail!("Name the tasks to fetch, or pass --all. See jmteb-rust tasks.");
            } else {
                names
                    .iter()
                    .map(|name| find(&tasks, name))
                    .collect::<Result<_>>()?
            };
            let loader = loader()?;
            for task in selected {
                let splits: Vec<&str> = match split {
                    Some(split) => vec![split.as_str()],
                    None => task.split_names(),
                };
                for split in splits {
                    let data = loader.load(task, split)?;
                    println!(
                        "{} {}: {} documents, {} queries ({} judged), {} qrels. {}",
                        task.name,
                        split,
                        data.corpus.len(),
                        data.queries.len(),
                        data.judged_queries().len(),
                        data.qrels.len(),
                        task.license
                    );
                }
            }
            println!("Cache: {}", loader.cache().display());
            Ok(())
        }
        Command::Export {
            task,
            split,
            output,
        } => {
            let task = find(&tasks, task)?;
            let data = loader()?.load(task, split)?;
            jmteb_rust::beir::write(task, &data, output)?;
            println!(
                "Wrote {} documents, {} queries and {} qrels to {}. License: {}.",
                data.corpus.len(),
                data.queries.len(),
                data.qrels.len(),
                output.display(),
                task.license
            );
            Ok(())
        }
    }
}

fn find<'a>(tasks: &'a [Task], name: &str) -> Result<&'a Task> {
    match jmteb_rust::find(tasks, name) {
        Some(task) => Ok(task),
        None => bail!(
            "Unknown task {name}. The tasks are: {}.",
            tasks
                .iter()
                .map(|task| task.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn print_tasks(tasks: &[Task]) {
    for task in tasks {
        let subset = task
            .subset
            .as_deref()
            .map(|subset| format!(" ({subset})"))
            .unwrap_or_default();
        println!(
            "{}{subset}  stage {}  {}",
            task.name, task.stage, task.description
        );
        println!(
            "  {}@{}  {}  {} documents",
            task.repository, task.revision, task.license, task.expected_documents
        );
        for split in &task.splits {
            let public = task
                .public_value(&split.name)
                .map(|value| format!("  {} nDCG@10 {:.5}", value.model, value.ndcg_at_10))
                .unwrap_or_default();
            println!(
                "  {}: {} queries, {} qrels{public}",
                split.name, split.expected_queries, split.expected_qrels
            );
        }
    }
}
