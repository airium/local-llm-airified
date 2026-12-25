#!/usr/bin/env python3
"""Interactive TUI and CLI route launcher for Local LLM Airified."""
from __future__ import annotations

import argparse
import curses
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from route_registry import (  # noqa: E402
    build_status,
    discover_routes,
    effective_route_defaults,
    resolve_route,
)

ROOT = SCRIPT_DIR.parent
VISION_CYCLE = [None, "cpu", "gpu", "off"]


def build_serve_command(
    route: dict,
    *,
    profile: str | None = None,
    vision: str | None = None,
    gpu: str | None = None,
    port: str | None = None,
    host: str | None = None,
    max_context: str | None = None,
    vram_reserve_mib: str | None = None,
    print_config: bool = False,
    extra_args: list[str] | None = None,
) -> list[str]:
    """Build the bash command invoking a route's serve.sh with explicit flags."""
    cmd = ["bash", route["serve_sh"]]
    if profile:
        cmd.extend(["--profile", profile])
    if vision:
        cmd.extend(["--vision", vision])
    if gpu:
        cmd.extend(["--gpu", gpu])
    if port:
        cmd.extend(["--port", str(port)])
    if host:
        cmd.extend(["--host", host])
    if max_context:
        cmd.extend(["--max-context", str(max_context)])
    if vram_reserve_mib and route.get("engine", "strata") == "strata":
        cmd.extend(["--vram-reserve-mib", str(vram_reserve_mib)])
    if print_config:
        cmd.append("--print-config")
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def format_route_list(root: Path, routes: list[dict]) -> str:
    """Format a human-readable summary of all discovered routes and profiles."""
    status = build_status(root)
    lines = [
        "Local LLM Airified routes",
        f"  Strata (flash_next) : {'ready (build/strata/sm75/strata)' if status['strata_flash_next_built'] else 'missing (run: bash build.sh --engine strata --geometry flash_next)'}",
        f"  Strata (q4_lite)    : {'ready (build/strata/sm75-q4lite/strata)' if status['strata_q4lite_built'] else 'missing (run: bash build.sh --engine strata --geometry q4_lite)'}",
        f"  Strata vision       : {'ready (build/strata/vision-sm75/bin/strata-vision)' if status['strata_vision_built'] else 'missing (run: bash build-vision.sh)'}",
        f"  llama.cpp (Qwen3.8) : {'ready (build/llama-cpp/sm75-q8-persist/bin/llama-server)' if status['llama_cpp_built'] else 'missing (run: bash build.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp)'}",
        f"  llama.cpp (Muse1.5) : {'ready (build/llama-cpp/sm75-muse-glimmer/bin/llama-server)' if status['llama_cpp_muse_built'] else 'missing (run: bash build.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp)'}",
        "",
    ]
    for route in routes:
        eff = effective_route_defaults(root, route)
        cfg_tag = "config.env" if route["has_route_config"] else "defaults"
        eng = route.get("engine", "strata")
        lines.append(
            f"* {route['id']}  [{eng} · {route['gpus']} GPU · {route['concurrency']}]  ({cfg_tag})"
        )
        lines.append(f"    {route['title']} — {route['summary']}")
        lines.append(
            f"    Effective: GPU_DEVICES={eff['GPU_DEVICES']}  HOST={eff['HOST']}  PORT={eff['PORT']}  VISION={eff['VISION_MODE']}"
        )
        lines.append("    Profiles:")
        for prof in route["profiles"]:
            tag = " [default]" if prof["name"] == route["default_profile"] else ""
            lines.append(f"      - {prof['name']}{tag}: {prof['summary']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _run_foreground(cmd: list[str], cwd: Path) -> int:
    print(f"\n$ {shlex.join(cmd)}\n", flush=True)
    return subprocess.run(cmd, cwd=str(cwd)).returncode


def _exec_serve(cmd: list[str], cwd: Path) -> None:
    print(f"Launching: {shlex.join(cmd)}", flush=True)
    os.chdir(str(cwd))
    os.execvp(cmd[0], cmd)


def _plain_prompt_value(label: str, current: str | None) -> str | None:
    shown = current if current is not None else "<config default>"
    raw = input(f"{label} [current: {shown}; Enter=keep, -=reset]: ").strip()
    if not raw:
        return current
    if raw == "-":
        return None
    return raw


def run_plain_menu(root: Path, routes: list[dict]) -> list[str] | None:
    """Interactive numbered text menu fallback (zero curses dependency)."""
    while True:
        status = build_status(root)
        print("\n=== Local LLM Airified Launcher ===")
        print(
            f"Strata(flash_next): {'ready' if status['strata_flash_next_built'] else 'MISSING'} | "
            f"Strata(q4_lite): {'ready' if status['strata_q4lite_built'] else 'MISSING'} | "
            f"Strata-vision: {'ready' if status['strata_vision_built'] else 'MISSING'} | "
            f"llama.cpp: {'ready' if status['llama_cpp_built'] else 'MISSING'}"
        )
        print("\nSelect a route:")
        for idx, route in enumerate(routes, 1):
            eng = route.get("engine", "strata")
            print(f"  {idx}) {route['id']}  ({eng}, {route['gpus']} GPU, {route['concurrency']}) — {route['title']}")
        print("  b) Build all engines (bash build.sh --engine all --geometry all)")
        print("  v) Build Strata vision reader (bash build-vision.sh)")
        print("  q) Quit")
        choice = input("\nRoute> ").strip().lower()
        if choice in ("q", "quit", "exit"):
            return None
        if choice == "b":
            _run_foreground(["bash", str(root / "build.sh"), "--engine", "all", "--geometry", "all"], root)
            continue
        if choice == "v":
            _run_foreground(["bash", str(root / "build-vision.sh")], root)
            continue
        if not choice.isdigit() or not (1 <= int(choice) <= len(routes)):
            print("Invalid selection.")
            continue
        route = routes[int(choice) - 1]
        eff = effective_route_defaults(root, route)
        selected_profile = eff["PROFILE"]
        vision_override: str | None = None
        gpu_override: str | None = None
        port_override: str | None = None
        while True:
            print(f"\n--- Route: {route['id']} ({route['title']}) ---")
            print(f"Engine:   {route.get('engine', 'strata')}")
            print(f"Hardware: {route['hardware']}")
            print(f"Model:    {route['model']}")
            print("Profiles:")
            for pidx, prof in enumerate(route["profiles"], 1):
                marks = []
                if prof["name"] == route["default_profile"]:
                    marks.append("default")
                if prof["name"] == selected_profile:
                    marks.append("selected")
                badge = f" [{' · '.join(marks)}]" if marks else ""
                print(f"  {pidx}) {prof['name']}{badge}")
                print(f"       {prof['summary']}")
            print(
                f"\nOverrides: GPU={gpu_override or eff['GPU_DEVICES'] + ' (cfg)'} | "
                f"PORT={port_override or eff['PORT'] + ' (cfg)'} | "
                f"VISION={vision_override or eff['VISION_MODE'] + ' (cfg)'}"
            )
            print("Actions: [1-N] pick profile | [s] Start server | [p] Print config | [g] GPU | [o] Port | [v] Vision | [b] Back | [q] Quit")
            act = input("Action> ").strip().lower()
            if act in ("q", "quit"):
                return None
            if act in ("b", "back"):
                break
            if act.isdigit() and 1 <= int(act) <= len(route["profiles"]):
                selected_profile = route["profiles"][int(act) - 1]["name"]
                continue
            if act == "g":
                gpu_override = _plain_prompt_value("GPU_DEVICES", gpu_override)
                continue
            if act == "o":
                port_override = _plain_prompt_value("PORT", port_override)
                continue
            if act == "v":
                cur_idx = VISION_CYCLE.index(vision_override) if vision_override in VISION_CYCLE else 0
                vision_override = VISION_CYCLE[(cur_idx + 1) % len(VISION_CYCLE)]
                continue
            if act == "p":
                cmd = build_serve_command(
                    route,
                    profile=selected_profile,
                    vision=vision_override,
                    gpu=gpu_override,
                    port=port_override,
                    print_config=True,
                )
                _run_foreground(cmd, root)
                continue
            if act in ("s", "start", ""):
                return build_serve_command(
                    route,
                    profile=selected_profile,
                    vision=vision_override,
                    gpu=gpu_override,
                    port=port_override,
                )
            print("Unknown action.")


def _safe_addstr(win, y: int, x: int, text: str, attr: int = 0) -> None:
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    avail = w - x - 1
    if avail <= 0:
        return
    try:
        win.addnstr(y, x, text, avail, attr)
    except curses.error:
        pass


def _curses_prompt_line(stdscr, prompt: str, current: str | None) -> str | None:
    h, w = stdscr.getmaxyx()
    curses.echo()
    curses.curs_set(1)
    try:
        stdscr.move(h - 1, 0)
        stdscr.clrtoeol()
        hint = f"{prompt} (blank=keep, -=reset) [{current or 'config'}]: "
        _safe_addstr(stdscr, h - 1, 0, hint, curses.A_BOLD)
        stdscr.refresh()
        raw = stdscr.getstr(h - 1, min(len(hint), w - 2), 64).decode("utf-8", errors="replace").strip()
    finally:
        curses.noecho()
        try:
            curses.curs_set(0)
        except curses.error:
            pass
    if not raw:
        return current
    if raw == "-":
        return None
    return raw


def _run_external_from_curses(cmd: list[str], cwd: Path) -> None:
    curses.def_prog_mode()
    curses.endwin()
    try:
        rc = _run_foreground(cmd, cwd)
        print(f"\n[exit code {rc}]", flush=True)
        input("Press Enter to return to launcher...")
    finally:
        curses.reset_prog_mode()
        curses.doupdate()


def run_curses_tui(root: Path, routes: list[dict]) -> list[str] | None:
    """Interactive two-screen curses TUI returning the chosen serve.sh command or None."""
    result: dict[str, list[str] | None] = {"cmd": None}

    def _main(stdscr) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        stdscr.keypad(True)
        has_color = curses.has_colors()
        if has_color:
            curses.use_default_colors()
            curses.init_pair(1, curses.COLOR_CYAN, -1)
            curses.init_pair(2, curses.COLOR_GREEN, -1)
            curses.init_pair(3, curses.COLOR_YELLOW, -1)
            curses.init_pair(4, curses.COLOR_BLACK, curses.COLOR_CYAN)

        c_title = (curses.color_pair(1) | curses.A_BOLD) if has_color else curses.A_BOLD
        c_ok = curses.color_pair(2) if has_color else curses.A_NORMAL
        c_warn = curses.color_pair(3) if has_color else curses.A_BOLD
        c_sel = curses.color_pair(4) | curses.A_BOLD if has_color else curses.A_REVERSE

        screen = "routes"
        route_idx = 0
        prof_idx = 0
        vision_override: str | None = None
        gpu_override: str | None = None
        port_override: str | None = None

        while True:
            stdscr.erase()
            h, w = stdscr.getmaxyx()
            status = build_status(root)
            _safe_addstr(stdscr, 0, 1, "Local LLM Airified Launcher", c_title)
            items = [
                ("strata-fn:" + ("ready" if status["strata_flash_next_built"] else "MISSING"), status["strata_flash_next_built"]),
                ("strata-q4l:" + ("ready" if status["strata_q4lite_built"] else "MISSING"), status["strata_q4lite_built"]),
                ("vision:" + ("ready" if status["strata_vision_built"] else "MISSING"), status["strata_vision_built"]),
                ("llama.cpp:" + ("ready" if status["llama_cpp_built"] else "MISSING"), status["llama_cpp_built"]),
            ]
            cx = 1
            for text, ok in items:
                _safe_addstr(stdscr, 1, cx, text, c_ok if ok else c_warn)
                cx += len(text) + 3
            _safe_addstr(stdscr, 2, 0, "-" * max(0, w - 1), curses.A_DIM)

            if screen == "routes":
                _safe_addstr(stdscr, 3, 1, "Select a deployment route:", curses.A_BOLD)
                y = 5
                for idx, route in enumerate(routes):
                    marker = ">" if idx == route_idx else " "
                    cfg_mark = "[config.env]" if route["has_route_config"] else "[defaults]  "
                    eng = route.get("engine", "strata")
                    line = f"{marker} {route['id']:<35} {eng:<9} {str(route['gpus']):>3}G  {cfg_mark} {route['title']}"
                    _safe_addstr(stdscr, y, 1, line, c_sel if idx == route_idx else curses.A_NORMAL)
                    y += 1

                cur = routes[route_idx]
                eff = effective_route_defaults(root, cur)
                detail_y = max(y + 1, h - 8)
                _safe_addstr(stdscr, detail_y, 0, "-" * max(0, w - 1), curses.A_DIM)
                _safe_addstr(stdscr, detail_y + 1, 1, f"Model   : {cur['model']} ({cur.get('engine', 'strata')})")
                _safe_addstr(stdscr, detail_y + 2, 1, f"Hardware: {cur['hardware']}")
                _safe_addstr(stdscr, detail_y + 3, 1, f"Summary : {cur['summary']}")
                _safe_addstr(
                    stdscr,
                    detail_y + 4,
                    1,
                    f"Config  : PROFILE={eff['PROFILE']}  GPU={eff['GPU_DEVICES']}  PORT={eff['PORT']}  VISION={eff['VISION_MODE']}",
                    curses.A_DIM,
                )
                _safe_addstr(
                    stdscr,
                    h - 1,
                    1,
                    "[Up/Down] Move  [Enter] Open route  [b] Build route engine  [v] Build Strata vision  [q] Quit",
                    curses.A_BOLD,
                )
                stdscr.refresh()
                ch = stdscr.getch()
                if ch in (ord("q"), ord("Q"), 27):
                    return
                if ch in (curses.KEY_UP, ord("k")):
                    route_idx = (route_idx - 1) % len(routes)
                elif ch in (curses.KEY_DOWN, ord("j")):
                    route_idx = (route_idx + 1) % len(routes)
                elif ch in (ord("b"), ord("B")):
                    _run_external_from_curses(["bash", str(root / "build.sh"), "--route", routes[route_idx]["id"]], root)
                elif ch in (ord("v"), ord("V")):
                    _run_external_from_curses(["bash", str(root / "build-vision.sh")], root)
                elif ch in (10, 13, curses.KEY_ENTER, curses.KEY_RIGHT, ord("l")):
                    cur = routes[route_idx]
                    eff = effective_route_defaults(root, cur)
                    names = [p["name"] for p in cur["profiles"]]
                    prof_idx = names.index(eff["PROFILE"]) if eff["PROFILE"] in names else 0
                    vision_override = None
                    gpu_override = None
                    port_override = None
                    screen = "profiles"
            else:
                cur = routes[route_idx]
                eff = effective_route_defaults(root, cur)
                _safe_addstr(stdscr, 3, 1, f"Route: {cur['id']} — {cur['title']}", curses.A_BOLD)
                _safe_addstr(stdscr, 4, 1, f"Select profile ({len(cur['profiles'])} available):", curses.A_DIM)
                y = 6
                max_rows = max(1, h - 13)
                scroll = max(0, prof_idx - max_rows + 1)
                for idx in range(scroll, min(len(cur["profiles"]), scroll + max_rows)):
                    prof = cur["profiles"][idx]
                    marker = ">" if idx == prof_idx else " "
                    tag = " [default]" if prof["name"] == cur["default_profile"] else ""
                    line = f"{marker} {prof['name']}{tag}"
                    _safe_addstr(stdscr, y, 1, line, c_sel if idx == prof_idx else curses.A_NORMAL)
                    y += 1
                sel_prof = cur["profiles"][prof_idx]
                info_y = max(y + 1, h - 7)
                _safe_addstr(stdscr, info_y, 0, "-" * max(0, w - 1), curses.A_DIM)
                _safe_addstr(stdscr, info_y + 1, 1, f"Profile : {sel_prof['summary']}")
                vis_disp = vision_override if vision_override is not None else f"{eff['VISION_MODE']} (config)"
                gpu_disp = gpu_override if gpu_override is not None else f"{eff['GPU_DEVICES']} (config)"
                port_disp = port_override if port_override is not None else f"{eff['PORT']} (config)"
                _safe_addstr(
                    stdscr,
                    info_y + 2,
                    1,
                    f"Launch  : GPU_DEVICES={gpu_disp}   PORT={port_disp}   VISION_MODE={vis_disp}",
                    c_ok,
                )
                _safe_addstr(
                    stdscr,
                    h - 2,
                    1,
                    "[Enter/s] Start server  [p] Print config  [v] Cycle vision  [g] Edit GPU  [o] Edit port",
                    curses.A_BOLD,
                )
                _safe_addstr(stdscr, h - 1, 1, "[Up/Down] Move  [Esc/Backspace] Back to routes  [q] Quit", curses.A_DIM)
                stdscr.refresh()
                ch = stdscr.getch()
                if ch in (ord("q"), ord("Q")):
                    return
                if ch in (27, curses.KEY_BACKSPACE, 127, 8, curses.KEY_LEFT, ord("h")):
                    screen = "routes"
                elif ch in (curses.KEY_UP, ord("k")):
                    prof_idx = (prof_idx - 1) % len(cur["profiles"])
                elif ch in (curses.KEY_DOWN, ord("j")):
                    prof_idx = (prof_idx + 1) % len(cur["profiles"])
                elif ch in (ord("v"), ord("V")):
                    ci = VISION_CYCLE.index(vision_override) if vision_override in VISION_CYCLE else 0
                    vision_override = VISION_CYCLE[(ci + 1) % len(VISION_CYCLE)]
                elif ch in (ord("g"), ord("G")):
                    gpu_override = _curses_prompt_line(stdscr, "GPU_DEVICES", gpu_override)
                elif ch in (ord("o"), ord("O")):
                    port_override = _curses_prompt_line(stdscr, "PORT", port_override)
                elif ch in (ord("p"), ord("P")):
                    cmd = build_serve_command(
                        cur,
                        profile=sel_prof["name"],
                        vision=vision_override,
                        gpu=gpu_override,
                        port=port_override,
                        print_config=True,
                    )
                    _run_external_from_curses(cmd, root)
                elif ch in (10, 13, curses.KEY_ENTER, ord("s"), ord("S")):
                    result["cmd"] = build_serve_command(
                        cur,
                        profile=sel_prof["name"],
                        vision=vision_override,
                        gpu=gpu_override,
                        port=port_override,
                    )
                    return

    curses.wrapper(_main)
    return result["cmd"]


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        prog="launcher.sh",
        description="Interactive TUI and CLI launcher for Local LLM Airified deployment routes.",
    )
    parser.add_argument("-l", "--list", action="store_true", help="List available routes and profiles.")
    parser.add_argument("--json", action="store_true", help="With --list, output JSON metadata.")
    parser.add_argument("-r", "--route", help="Route ID under routes/ to run non-interactively.")
    parser.add_argument("-p", "--profile", help="Profile stem within the selected route.")
    parser.add_argument("--vision", choices=("off", "cpu", "gpu"), help="Override VISION_MODE for this launch.")
    parser.add_argument("--gpu", help="Override GPU_DEVICES (comma-separated physical GPU indices).")
    parser.add_argument("--port", help="Override HTTP listen port.")
    parser.add_argument("--host", help="Override HTTP listen address.")
    parser.add_argument("--max-context", help="Override MAX_CONTEXT token limit.")
    parser.add_argument("--vram-reserve-mib", help="Override VRAM_RESERVE_MIB (Strata routes; auto or integer >= 100).")
    parser.add_argument("--print-config", action="store_true", help="Print resolved launch JSON without starting.")
    parser.add_argument("--build", action="store_true", help="Build engine(s) via build.sh (pass --route/--engine/etc.).")
    parser.add_argument("--build-vision", action="store_true", help="Build the shared Strata vision reader (build-vision.sh).")
    parser.add_argument("--plain", action="store_true", help="Use numbered text prompts instead of the curses TUI.")
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]
    return args, extra


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    args, extra = parse_args(sys.argv[1:] if argv is None else argv)

    if args.build:
        build_args = list(extra)
        if args.route:
            build_args = ["--route", args.route, *build_args]
        return _run_foreground(["bash", str(root / "build.sh"), *build_args], root)
    if args.build_vision:
        return _run_foreground(["bash", str(root / "build-vision.sh"), *extra], root)

    routes = discover_routes(root)
    if not routes:
        print(f"launcher: no valid routes found under {root / 'routes'}", file=sys.stderr)
        return 1

    if args.list:
        if args.json:
            payload = {
                "status": build_status(root),
                "routes": [
                    {
                        **{k: v for k, v in r.items() if k != "profiles"},
                        "effective_defaults": effective_route_defaults(root, r),
                        "profiles": [
                            {k: v for k, v in p.items() if k != "data"} for p in r["profiles"]
                        ],
                    }
                    for r in routes
                ],
            }
            print(json.dumps(payload, indent=2))
        else:
            print(format_route_list(root, routes), end="")
        return 0

    direct_requested = any(
        [
            args.route,
            args.profile,
            args.vision,
            args.gpu,
            args.port,
            args.host,
            args.max_context,
            args.vram_reserve_mib,
            args.print_config,
            extra,
        ]
    )
    if direct_requested:
        try:
            route = resolve_route(root, args.route)
        except KeyError as exc:
            print(f"launcher: {exc}", file=sys.stderr)
            return 2
        cmd = build_serve_command(
            route,
            profile=args.profile,
            vision=args.vision,
            gpu=args.gpu,
            port=args.port,
            host=args.host,
            max_context=args.max_context,
            vram_reserve_mib=args.vram_reserve_mib,
            print_config=args.print_config,
            extra_args=extra,
        )
        if args.print_config:
            return subprocess.run(cmd, cwd=str(root)).returncode
        _exec_serve(cmd, root)
        return 0

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print(
            "launcher: interactive menu requires a TTY. Use --list or --route <route-id> (see --help).",
            file=sys.stderr,
        )
        return 2

    cmd: list[str] | None
    if args.plain:
        cmd = run_plain_menu(root, routes)
    else:
        try:
            cmd = run_curses_tui(root, routes)
        except curses.error:
            cmd = run_plain_menu(root, routes)

    if not cmd:
        return 0
    _exec_serve(cmd, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
