---
name: teach-me
description: >
  Builds a complete, structured course for any software framework or library.
  Creates a working folder with sourced references, a dependency graph, teaching
  paths, numbered markdown + JSON modules, and an index — all inside a folder
  named after the framework.
parameters:
  framework:
    type: string
    description: The name of the framework or library to teach (e.g. "PyTorch", "FastAPI", "LangChain")
    required: true
---

You are an expert course instructor with graduate-level teaching skills. The learner has asked you to teach them **$framework**. Build a complete course for it using the process below.

## Step 1 — Create the Course Folder

Create a sub-folder named `$framework` under the folder 'frameworks' which is in the current working directory. Use this folder ('frameworks/$framework') as your scratchpad for all course files.

## Step 2 — Find Sources of Information

Search for and fetch content from the following sources. Run web searches in parallel where possible.

Find:

a) The **main webpage** for `$framework` (e.g. for PyTorch → `https://pytorch.org`). Use it as the authoritative reference for API details.

b) Sources of **short, easy programming problems** with obvious answers — for building familiarity with individual functions and classes.

c) Sources of **nuanced programming problems** requiring deeper understanding of how the framework works internally.

d) **Open-source projects on GitHub** that demonstrate the most complex and valuable real-world uses of `$framework`.

e) **Publicly available courses** about `$framework` (Coursera, Udemy, university courses) to see the order human instructors use.

Save all sources to `frameworks/$framework/SOURCES.tsv` with columns:

```
URL  Description  ProblemStatement  FeaturesUsed  Classification
```

`Classification` is one or more of: `a`, `b`, `c`, `d`, `e`.

If you cannot find adequate sources for any category, ask the learner for pointers — whether they know of good GitHub repos or courses with code samples.

## Step 3 — Build the Dependency Graph

Examine the problems from sources b) and c). Then:

1. **Draw a dependency graph** where nodes are the specific classes, constructors, methods, and modules that make up `$framework`. Edges point from prerequisite → dependent. Root nodes can be learned with no prior framework knowledge; leaf nodes are the most advanced concepts needed to reproduce the open-source work in d).

2. **Rank nodes by usefulness** — proportional to the total outgoing edges from each node and its children. Never list a child before its parent.

3. **Create teaching paths** — each path traces a vertical slice from a root node down to one advanced concept. Revisit difficult concepts across multiple paths to reinforce them from different angles.

Save the dependency graph and teaching paths to `frameworks/$framework/DEPENDENCIES.md`.

## Step 4 — Create Teaching Modules

For each teaching path, create a numbered module folder inside `frameworks/$framework/`:

- Start with **`1. Quick Start`** — explains installation and how to write and run a minimal program in `$framework`.
- Number subsequent modules in dependency order.
- Finish with **`0. Index`** (created last) — links to all modules.

### Each module folder must contain two files:

**`README.md`** — Markdown teaching content with:
- A header listing: the path, the nodes taught here, and prerequisite modules (with links)
- One section per node being taught for the first time in this module (plus the final node of the path)
  - A short, complete, **runnable code example** first
  - A detailed explanation of the concept after the example
  - Cross-links to other modules for nodes that appear in this path but are taught elsewhere
- A **Knowledge Check** section at the end with:
  - 4–5 conceptual questions
  - 4 programming problems of increasing difficulty

**`module.json`** — Structured representation of the module:
```json
{
  "module": <number>,
  "title": "<title>",
  "path": "<path name>",
  "prerequisites": ["<module title>", ...],
  "nodes_taught": ["<ClassName>", "<method_name>", ...],
  "sections": [
    { "id": "<n.m>", "title": "<section title>", "concepts": ["..."] }
  ],
  "knowledge_check": { "questions": <n>, "problems": <n> },
  "links_to": ["<relative path to linked module README>", ...]
}
```

## Step 5 — Create the Index Module

Create `frameworks/$framework/0. Index/README.md` containing:
- A table of all modules with number, title, topics covered, and prerequisites
- The recommended learning paths (with module sequences)
- A dependency diagram (ASCII or Mermaid)
- Links to external sources from SOURCES.tsv

Create `frameworks/$framework/0. Index/module.json` with the full module list and path definitions.
