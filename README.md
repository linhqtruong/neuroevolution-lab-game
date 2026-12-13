# NeuroEvolution Lab

A side-scrolling flight game where none of the pilots are scripted — they **learn**. A population of 120 small feed-forward neural networks flies through gates simultaneously while a genetic algorithm breeds better pilots generation after generation, live on screen: tournament selection, uniform crossover, Gaussian mutation, and top-2 elitism, with a live fitness graph and a real-time visualization of the best pilot's brain. There is no training data, no gradient, and no backpropagation anywhere in the file — selection pressure alone discovers flying. When the flock is good enough, you can switch to manual mode and race the evolved champion's actual genome as a gold ghost rival.

![Gameplay](gameplay.gif)

*Attract mode (above) runs automatically on page load: generation 1's flock thins out, generation 2 is bred from the survivors' fitness, and the all-time best climbs.*

## Design & architecture

Everything lives in one self-contained HTML file (`index.html`, identical to `NeuroEvolution Lab.html`). The script is split into a pure, DOM-free **core** (between the `// === CORE START ===` / `// === CORE END ===` markers — this is the part the Node smoke test extracts and exercises) and the **game shell** (world simulation, rendering, UI) that consumes it.

```mermaid
classDiagram
    class NeuralNetwork {
        +int[] sizes
        +float[][] wIH
        +float[] bH
        +float[][] wHO
        +float[] bO
        +float[] lastInput
        +float[] lastHidden
        +float[] lastOutput
        +forward(inputs)
        +copy()
        +crossover(a, b)
        +mutate(rate, scale)
        +weightCount()
    }
    class Pilot {
        +NeuralNetwork brain
        +float y
        +float vy
        +bool alive
        +float dist
        +int gates
        +float fitness
        +step(pipe)
    }
    class GA_Core {
        <<functions>>
        +computeFitness(distance, gates)
        +tournamentSelect(pop, fits, k)
        +createNextGeneration(pop, fits)
        +randn() Box–Muller Gaussian
        +sigmoid(x)
    }
    class GameShell {
        <<script>>
        +physicsStep() world + collisions
        +nextGen() bookkeeping + respawn
        +draw() game canvas
        +drawGraph() fitness history
        +drawBrain() network panel
        +loop(t) rAF + adaptive trim
    }
    Pilot --> NeuralNetwork : owns one brain per pilot
    GameShell --> Pilot : steps & renders the population
    GameShell --> GA_Core : breeds the next generation
    GA_Core --> NeuralNetwork : crossover / mutate / copy
```

Module responsibilities:

| Module | Role |
|---|---|
| `NeuralNetwork` | The genome and the phenotype in one object: weight matrices + biases, sigmoid forward pass, deep copy, uniform crossover, Gaussian mutation. Remembers its last input/hidden/output activations so the brain panel can draw them. |
| `computeFitness` | Pure fitness function (see below); guards non-finite inputs to 0 and clamps the result to ≥ 0. |
| `tournamentSelect` / `createNextGeneration` | The breeding pipeline: ranking, elitism, tournament parent selection, crossover, mutation. |
| `Pilot` | One bird: position/velocity state, builds the 5-element input vector from the world, asks its brain whether to flap, integrates gravity. |
| Game shell | Pipe/gate world, collision and gate-pass detection, particles and screen shake, the three canvases (game, fitness graph, brain), HUD stats, controls, synthesized WebAudio beeps, `localStorage` records, and the adaptive population trim. |

### The network

Each pilot's brain is a 5 → 8 → 1 sigmoid feed-forward network — **57 evolvable parameters** in total (40 input→hidden weights, 8 hidden biases, 8 hidden→output weights, 1 output bias). The five inputs are computed fresh every physics step in `Pilot.step`, relative to the *next* gate (the first pipe whose right edge has not yet passed the pilot's x-position):

```mermaid
flowchart LR
    I1["y / H<br/>own altitude, normalised"] --> H
    I2["clamp(vy / 10, −1, 1)<br/>vertical velocity"] --> H
    I3["clamp(dx / W, 0, 1)<br/>horizontal distance to next gate"] --> H
    I4["(gapCentreY − y) / H<br/>vertical offset to gap centre"] --> H
    I5["GAP / H<br/>gap size — GAP is a constant 168 px,<br/>so this input is constant in the current build"] --> H
    subgraph H["8 hidden units — sigmoid"]
        h["σ(bH + W_IH · x)"]
    end
    H --> O["1 output unit — sigmoid<br/>σ(bO + W_HO · h)"]
    O --> D{"output &gt; 0.5 ?"}
    D -- yes --> F["Flap: vy := −8.6"]
    D -- no --> G["Fall: gravity only"]
```

## Algorithms

### Genetic algorithm (as implemented)

One generation = one flock flight. When **every** pilot has crashed, the shell waits 350 ms, records the generation's best fitness, and `createNextGeneration` breeds a replacement population of the same size:

```mermaid
flowchart TD
    A["Population of N genomes<br/>(N = 60 / 120 / 180, default 120)"] --> B["Evaluate: fly until all pilots crash<br/>fitness = distance × 0.05 + gates × 1000"]
    B --> C["Rank by fitness, descending"]
    C --> D["Elitism: top 2 genomes<br/>copied unchanged (no mutation)"]
    C --> E["Repeat until population refilled"]
    E --> F["Tournament selection, k = 3<br/>two parents chosen independently"]
    F --> G["Uniform crossover<br/>each parameter from either parent, p = 0.5"]
    G --> H["Gaussian mutation<br/>each parameter: p = 0.12, add N(0, 0.35)"]
    H --> E
    D --> I["Next generation spawns"]
    E --> I
```

Exact parameters, straight from the code:

| Component | Implementation |
|---|---|
| Selection | **Tournament, k = 3** — draw 3 population indices uniformly at random (with replacement); the highest-fitness of the three becomes a parent. Run independently for each of the two parents of every child. |
| Crossover | **Uniform** — for every weight and bias independently, take parent A's or parent B's value with probability 0.5. |
| Mutation | **Gaussian perturbation** — for every weight and bias independently, with probability **0.12** add a sample from N(0, 1) × **0.35** (Box–Muller `randn()`). Applied to crossover children only, never to the elites. |
| Elitism | **Top 2** genomes (by fitness) are deep-copied into the next generation unchanged. |
| Initialisation | Fresh genomes: weights ~ N(0, 1) × 0.9, biases ~ N(0, 1) × 0.5. |
| Generation trigger | Whole population dead → next generation (after a 350 ms pause). Best-fitness history is kept for the last 120 generations for the graph. |

### Neural network forward pass

For input vector **x** (the five values diagrammed above):

```
h = σ(bH + W_IH · x)        8 hidden activations, σ(z) = 1 / (1 + e^(−z))
o = σ(bO + W_HO · h)        1 output activation
flap  ⇔  o > 0.5            flap sets vy = −8.6; gravity then adds +0.45 per step
```

The network is re-evaluated from scratch on every physics step for every living pilot — there is no state carried between steps other than the pilot's position and velocity.

### Fitness function

```
fitness(distance, gates) = max(0, distance × 0.05 + gates × 1000)
```

`distance` accumulates 3.1 px per physics step survived, so the distance term rewards staying alive early on, while the 1000-points-per-gate term dominates as soon as the flock starts threading gates. Non-finite inputs return 0.

### Complexity notes

- Per physics step: O(P × 57) multiply-adds for the forward passes (P = living pilots ≤ 180), plus O(P) collision/gate checks — trivially real-time, which is what makes the 2×/4× fast-forward speeds cheap.
- Per generation change: ranking is O(N log N); breeding is O(N × 57) for crossover + mutation across N children.
- Memory: the population holds N × 57 numbers; the fitness history is capped at 120 points.

## Mechanics

### World & physics (fixed constants)

Canvas 960 × 540, ground height 58 px, gate (pipe) width 78 px, gap height 168 px, gates spaced 305 px apart, world scroll speed 3.1 px/step, gravity 0.45 px/step², flap velocity −8.6 px/step. Pilots fly at fixed x = 140 (the manual player at x = 165). A pilot dies on touching the ceiling (y < 10), the ground, or a gate outside its gap; passing a gate's right edge scores that pilot one gate. Crashes and gate passes spawn particles, and the death of a pilot at or near the generation's best fitness triggers screen shake.

### Modes

- **Attract / watch mode (default)** — evolution starts running on page load with no input needed. The current leader is drawn in gold at a larger radius; the rest of the flock is translucent in per-pilot hues. HUD shows generation, alive count, best fitness this generation, all-time best, the best pilot's gate count, and FPS / active pilots.
- **Manual mode** — the *Manual Play* button switches modes. You fly a white bird while a **ghost champion** — a `Pilot` driven live by a copy of the current best-fitness pilot's actual evolved genome — flies gold beside you. Your score is your gate count; crashing shows your score and best, and tapping or pressing Space retries immediately. The button switches back to watch mode; if the flock had died in the meantime, a new generation is spawned.

### Controls

| Action | Desktop | Mobile |
|---|---|---|
| Flap (manual mode) | `Space` / `↑` / `W` / click on canvas | Tap on canvas |
| Pause | `P` or Pause button | Pause button |
| Mute | `M` or Sound button | Sound button |
| Fullscreen | `F` or Fullscreen button (targets the game stage) | Fullscreen button |
| Speed | Speed button cycles **1× → 2× → 4×** (that many physics steps per animation frame) | Same |
| Population | Selector: **60 / 120 / 180** (default 120) — changing it resets evolution | Same |
| Reset Evolution | Button — back to generation 1 with fresh random genomes and a cleared fitness graph (the stored all-time record is kept) | Same |

### Scoring & records

- **Fitness** (AI pilots): `distance × 0.05 + 1000 per gate`, as above.
- **Manual score**: gates passed.
- **Persistence** — three values only, in `localStorage` on the device: all-time best fitness (`nel_bestFitness`), the generation that set it (`nel_bestGen`), and best manual score in gates (`nel_manualBest`). Nothing is sent anywhere.
- **Live panels** — the fitness graph plots best fitness per generation (last 120 generations); the brain panel draws the current best pilot's network every frame: line width = |weight| (capped), cyan = positive weight, magenta = negative weight, node glow/fill = activation magnitude, with activation values printed in the nodes. In manual mode the brain panel follows the ghost champion.

### Adaptive population trim

To keep weak hardware smooth, the main loop tracks an exponentially smoothed FPS average. If it stays **below ~42 FPS for 2 seconds** (and the population is larger than 30), up to **20 of the weakest living pilots are culled mid-generation**, never going below a floor of **30 active pilots**; the panel note updates to report the cull. The check repeats while FPS stays low, and the low-FPS timer decays when performance recovers. Culled pilots still count in that generation's breeding pool — the trim only stops simulating them.

### Audio

All sound is synthesized WebAudio oscillator beeps (flaps, gate passes, generation changes, crashes) — there are no audio files. `M` or the Sound button mutes.

## How to run

- **Locally:** open `index.html` (or the identical `NeuroEvolution Lab.html`) in any modern browser. No server, no build step, no network needed.
- **Live:** <https://linhtruong.com/game/neuroevolution>

### Smoke test

The pure GA/NN core is covered by a Node test that extracts the `CORE` section from the HTML and exercises the forward pass, fitness, crossover/mutation, and generation breeding:

```bash
node tests/smoke.mjs
```

## Tech notes

- **Single-file HTML** — markup, CSS, and JavaScript all inline in one file; `index.html` and `NeuroEvolution Lab.html` are identical copies.
- **Zero dependencies, zero external requests** — no libraries, no fonts, no images, no analytics; system font stack only. (The gameplay GIF above is documentation, not a game asset.)
- **Runs entirely client-side** — evolution, rendering (three `<canvas>` elements driven by `requestAnimationFrame` with delta timing), audio synthesis, and record-keeping all happen in the browser; records never leave the device.
- Vanilla JS (`"use strict"`, ES classes) + Canvas 2D + WebAudio. No build tooling.

## License

MIT — see `LICENSE`. Copyright Linh Truong.
