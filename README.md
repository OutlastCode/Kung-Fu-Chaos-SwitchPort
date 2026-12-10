# Kung Fu Chaos for Nintendo Switch

An unofficial, **100% game-code-free** Nintendo Switch port of the original Xbox game **Kung Fu Chaos** (*Bring Your Own `.iso`*).

Unlike static recompilation builds that embed lifted game code inside the executable, this public release ships **zero proprietary game code, zero generated C from the game binary, and zero copyrighted assets**. At launch, it verifies your own retail Xbox `default.xbe` and executes it natively on the Switch’s ARM64 CPU via a clean-room x86-to-ARM64 JIT compiler paired with an Xbox kernel/audio/input runtime and an OpenGL NV2A renderer. Every release build is enforced by a fail-closed ELF & linker-map audit (`0` lifted game symbols, `0` generated C objects).

---

## Performance

Press **`ZL + ZR + Plus`** on Player 1’s controller (or **`SL + SR + Start`** on a single sideways Joy-Con) to open the in-game CPU boost menu, then press **`A`** to toggle `1785 MHz` boost on/off and **`B`** to close. The port starts at the **handheld stock clock (`1020 MHz`)** by default (or set `RECOMP_NX_CPU_BOOST=1` in `kfc-gpu.env` to enable boost at launch); clocks restore automatically on exit.

Measured in **handheld mode** (`640×480` progressive with linear scaling and a warm shader cache):

| Mode | Expected Frame Rate |
| --- | --- |
| **Handheld (Stock `1020 MHz`, no overclock)** | **35–40 FPS** *(~31–43 FPS depending on stage & action)* |
| **Handheld (Overclocked CPU `1785 MHz`)** | **55–60 FPS** |

### First-Play Shader Hitches

Expect occasional lag spikes the **first time** you play a stage or encounter a new visual effect on a fresh install. The Switch compiles OpenGL shader programs on demand and saves their recipes to `/switch/kungfuchaos/gl-progcache-*.bin` on your SD card.

- For each shader the game has seen, the compile hitch is a one-time cost.
- Keep the `gl-progcache-*.bin` files between sessions — the port prewarms saved shaders on startup so repeat playthroughs are much smoother.

---

## What You Need

- A Nintendo Switch running **Atmosphère** and the **Homebrew Menu** (launched via **title takeover**, not applet mode), plus a microSD card.
- Your own matching original Xbox **Kung Fu Chaos** retail disc dump (**USA/Asia** release — English, French, German, Title ID `4D530031`).
  - Exact verified `default.xbe`:
    - **Size:** `3,653,632` bytes
    - **SHA-256:** `ebdd732d77ee72058cbf69fbcc2b9426286e4a1f3a7c50a9fb19a1b5b8b95635`
- **SD card free space:**
  - **ISO / XISO install:** allow about **3.5 GB free after copying the ISO** (~**7.1 GB total** during first-time import for a 3.48 GB XISO). FAT32 accepts the tested XISO; larger images over FAT32’s 4 GB limit can be supplied as extracted files.
  - **Pre-extracted disc:** allow about **4 GB total**.

---

## Install on Switch

No PC tool or extraction script is required — just drop your `.iso` onto the SD card and launch.

1. Download **`kfc-switch-0.6.3-public-install.zip`** from [**Releases**](https://github.com/OutlastCode/Kung-Fu-Chaos-SwitchPort/releases) and unzip it. The kit contains `switch/kungfuchaos/kfc.nro`, `kfc-gpu.env`, an empty `game/` folder, `INSTALL.txt`, and third-party licenses.
2. Place **one** uncompressed `.iso` or `.xiso` from your retail disc inside `switch/kungfuchaos/game/` (any filename ending in `.iso` or `.xiso`).
   - *Already extracted?* Copy all extracted files and folders into `switch/kungfuchaos/game/` so `default.xbe` sits directly inside `game/`.
3. Copy the `switch/` folder to the **root** of your microSD card (merge folders if prompted):
   ```text
   sdmc:/switch/kungfuchaos/kfc.nro
   sdmc:/switch/kungfuchaos/kfc-gpu.env
   sdmc:/switch/kungfuchaos/game/your-disc.iso   (or extracted files)
   ```
4. On your Switch, **hold `R`** while opening any installed game from the HOME Menu and keep holding `R` through user selection until the Homebrew Menu opens (**title takeover / full RAM mode**). Launch **Kung Fu Chaos**.
   - **Using a HOME Menu forwarder (e.g., Sphaira):** target `/switch/kungfuchaos/kfc.nro` in **application mode** with a **39-bit address space** (required for the port’s 4 GiB Xbox guest virtual address reservation and 32 MiB ARM64 JIT `CodeMemory`; 36-bit forwarders will fail to map guest memory).
5. On first launch with an `.iso`, let the on-Switch importer verify and extract the disc files automatically — the game launches right after.
   - If import is interrupted, leave the `.iso` in place and relaunch to resume.
   - Once the game has launched successfully, you can remove the `.iso` to reclaim SD space and keep `game/imported/`.

**Updating an existing install:** replace **only** `/switch/kungfuchaos/kfc.nro` and keep your `game/`, `kfc-gpu.env`, `hdd/` saves, and shader cache files (`gl-progcache-*.bin`).

---

## Controls & Local Multiplayer

See [switch/release/INSTALL.txt](switch/release/INSTALL.txt) for the complete control guide (handheld, Pro Controller, paired Joy-Con, single sideways Joy-Con, and 4-player local multiplayer).

### Default Full-Controller Layout (Handheld / Pro / Paired Joy-Con)
| Switch Input | Action (Xbox Equivalent) |
| --- | --- |
| **Left Stick** | Move |
| **B** | Jump (Xbox `A`) |
| **A** | Grab (Xbox `B`) |
| **Y** | Punch (Xbox `X`) |
| **X** | Kick (Xbox `Y`) |
| **R** | Spin / running attack |
| **L** | Heavy attack |
| **ZL / ZR** | Left / Right triggers |
| **Plus / Minus** | Start (Pause) / Back |

*(The game displays original Xbox button prompts — press Switch **B** for Xbox **A**, **A** for **B**, **Y** for **X**, and **X** for **Y**.)*

### Local Multiplayer (Up to 4 Players)
- At **Battle Game** character select, the native Switch Controller Support screen opens automatically when fewer than two controllers are connected.
- To reopen Controller Support manually, hold **stick-click** and press **Start** (`Plus`, or `Minus` on a single left Joy-Con). Register full pads with `L + R` or sideways Joy-Con with `SL + SR`.

---

## Cheat Codes

Using Player 1’s handheld controls, paired Joy-Con, or Pro Controller at the **main menu** (with *Ninja Challenge* and *Battle Game* visible): **click and hold the Left Stick** while tapping the sequence below using the **D-pad** for arrows and **`L`** for `L`, then release the stick after the last input.

| Effect | Xbox Mnemonic | Switch Buttons |
| --- | --- | --- |
| Unlock all characters | `BAWDYBALLAD` | `A, B, L, ↓, X, A, B, ←, ←, B, ↓` |
| Unlock all stages | `LADYRADAR` | `←, B, ↓, X, →, B, ↓, B, →` |
| Activate all permanent unlock cheats | `LUXURYLARD` | `←, ↑, Y, ↑, →, X, ←, B, →, ↓` |
| Unlock four-star rewards | `ALLBRAWL` | `B, ←, ←, A, →, B, L, ←` |
| Unlock alternate costumes (for unlocked characters) | `BADBABY` | `A, B, ↓, A, B, A, X` |
| Unlock cast bios | `BLARBDRAWL` | `A, ←, B, →, A, ↓, →, B, L, ←` |
| Unlock Island Scenes | `BAYSAWAY` | `A, B, X, +, B, L, B, X` |
| Unlock Championship | `SLAYDAY` | `+, ←, B, X, ↓, B, X` |
| Unlock Miniseries | `SLYSUBURB` | `+, ←, X, +, ↑, A, ↑, →, A` |
| Unlock Candi Roll | `LADYSDAY` | `←, B, ↓, X, +, ↓, B, X` |
| Unlock Captain Won Ton | `LARDYBUD` | `←, B, →, ↓, X, A, ↑, ↓` |
| Unlock Shao Ting | `WALRUSBALDY` | `L, B, ←, →, ↑, +, A, B, ←, ↓, X` |
| Silent-film visual mode | `SALADDAYS` | `+, B, ←, B, ↓, ↓, B, X, +` |
| Ninja Challenge co-op (Xbox ports 1 & 4) | `BUDDY` | `A, ↑, ↓, ↓, X` |

*(Translated from the original Xbox button sequences to the default Switch layout. Ninja Challenge co-op is not yet verified with Switch controller assignment.)*

---

## Build from Source

Building the Switch NRO requires **zero retail disc files or game data**.

### Prerequisites
- Bash, CMake (`>= 3.20`), Ninja, Python 3
- [devkitPro Switch toolchain](https://devkitpro.org/wiki/Getting_Started) (`devkitA64`, `libnx`, `switch-sdl2`, `switch-mesa`, `switch-libdrm_nouveau`)
  - If you only have base `devkitA64`/`libnx` installed, `python3 tools/setup-switch-sdk.py` can stage a local pinned SDK overlay using [docs/switch-sdk-packages.json](docs/switch-sdk-packages.json).

### Build & Audit the Switch Public NRO + Install ZIP
```sh
export DEVKITPRO=/opt/devkitpro   # or path to your local SDK overlay
bash switch/build-public.sh
```
This configures with `-DKFC_PUBLIC_NRO=ON -DKFC_NX_GPU_DEFAULT=ON`, builds `build-nx-public/kfc_recomp.nro`, runs the fail-closed ELF & linker-map audit (`0` lifted game symbols, `0` generated C objects), and packages `build-nx-public/kfc-switch-0.6.3-public-install.zip`.

### Run Host CPU / ARM64 JIT Unit Tests (macOS / Linux)
```sh
cmake -S . -B build-host -G Ninja -DKFC_PUBLIC_NRO=ON
cmake --build build-host --target kfc_cpu_tests
ctest --test-dir build-host --output-on-failure
```
On ARM64 hosts (e.g., Apple Silicon or ARM64 Linux), CTest runs both the x86 reference interpreter (`kfc_cpu_interp`) and the live ARM64 JIT (`kfc_cpu_jit`).

---

## Troubleshooting

- If first-launch import fails, double-check that your disc matches the supported `default.xbe` SHA-256 above and that your SD card has enough free space. Leave the `.iso` in place and relaunch to resume.
- For bug reports, copy `runtime.log` and `runtime-errors.log` from `/switch/kungfuchaos/` before launching again and note which stage and action triggered the issue.

---

## Credits & Legal

- **Kung Fu Chaos** was developed by **Just Add Monsters** and published by **Microsoft Game Studios**. This project is an independent, non-commercial fan port and includes **no copyrighted game code or assets**.
- Built on the Xbox runtime and community port work of:
  - [maxiumpro/kungfuchaos-recomp](https://github.com/maxiumpro/kungfuchaos-recomp) & [sp00nznet/xboxrecomp](https://github.com/sp00nznet/xboxrecomp) (Xbox runtime & game patches)
  - [NFSU2-SW](https://github.com/antoxa2584x/nfsu2-sw) & [NFSU1-SW](https://github.com/antoxa2584x/nfsu1-sw) (Switch OS layer, OpenGL NV2A renderer & command batching)
  - [SCDA-NX](https://github.com/itouchdennis/scda-nx) (Horizon multi-alias guest memory mapping & 4-segment upload ring)
  - [WOTW-NX](https://github.com/JohnJames29/WOTW-NX) (Native Switch Controller Support & local multiplayer pairing)
  - [KartPadNX](https://github.com/KawaiiBunga/KartPadNX) (Switch clock service & in-game CPU boost toggle)
  - [xemu](https://xemu.app/) (Xbox hardware reference & attributed audio runtime code)
- See [LICENSE](LICENSE), [third_party/xboxrecomp-kfc/NOTICE](third_party/xboxrecomp-kfc/NOTICE), and [docs/upstream-lock.json](docs/upstream-lock.json) for full license texts and attribution.
