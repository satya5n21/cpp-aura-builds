# cpp-aura-builds

**"Who said AI can't write good C++."** This repo is an experiment in proving otherwise.

Each folder is a self-contained, visually interactive C++ project written with an
AI coding assistant. The bar for every project:

- **Modern C++** (C++20 or newer), with zero warnings under `-Wall -Wextra -Wpedantic`
- **The C++ does the heavy lifting.** The simulation and maths run on the CPU, and graphics libraries are only used to open a window and draw the result
- **Measured, not claimed.** Every project reports real FPS and frame-time numbers
- **Impressive to look at.** You should want to play with it

## Projects

| Project | What it is | Highlights |
|---|---|---|
| [aurora-fluid](aurora-fluid/) | Real-time fluid you stir with the mouse | Navier–Stokes solver on a MAC grid, custom thread pool, 120k particles, ~2.4 ms per frame |

More to come.

## Building

Each project has its own `README.md` with build steps. They share a common setup:

- CMake 3.24 or newer, with Ninja
- GCC (tested with WinLibs GCC 16 on Windows) or MSVC
