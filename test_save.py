#!/usr/bin/env python3
"""
test_save.py: the viewer's "Save settings" / "Load settings" against a settings file, in a headless browser.

  python3 test_save.py VIEWER.html SETTINGS.json [--chrome /usr/bin/google-chrome] [--keep DIR]

Three checks (all must pass; exit 1 otherwise):
  (a) unchanged page: the saved file equals SETTINGS.json key by key ("saved", "time_s", "viewer" are stamped by the save).
  (b) changed page: a strand setting, the lrat rule inputs, a field setting, the render settings, the see-through length and
      the camera distance are changed in the UI; every one of them must appear in the saved file with the value set.
  (c) loading the file from (b) into a fresh page restores those settings in the UI, and saving again gives the same file.
The page is run on the software renderer (swiftshader) with a small window: slow, but only the saved values matter here.
SETTINGS.json must already hold every key the page writes (lrat_rule, ray_step, passes, slider_ranges.e_st): a settings file
from before those controls gets them on its first save, which check (a) then reports.
"""
import json, os, sys, tempfile
from playwright.sync_api import sync_playwright

IGNORE_TOP = {"saved", "time_s", "viewer"}   # stamped by the save itself


def differences(a, b, path=""):
    """(path, a, b) for every difference between two JSON values; numbers compare as numbers"""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}" if path else k
            if k not in a: out.append((p, "(absent)", b[k]))
            elif k not in b: out.append((p, a[k], "(absent)"))
            else: out += differences(a[k], b[k], p)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)): out += differences(x, y, f"{path}[{i}]")
    elif a != b:
        out.append((path, a, b))
    return out


def compare(label, want, got):
    diffs = [d for d in differences(want, got) if d[0].split(".")[0].split("[")[0] not in IGNORE_TOP]
    for p, a, b in diffs:
        print(f"    {p}: expected {json.dumps(a)[:100]}  got {json.dumps(b)[:100]}")
    print(f"  {label}: {'PASS' if not diffs else f'FAIL ({len(diffs)} difference(s))'}")
    return not diffs


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        sys.exit(__doc__)
    viewer, settings_file = os.path.abspath(args[0]), os.path.abspath(args[1])
    chrome = args[args.index("--chrome") + 1] if "--chrome" in args else os.environ.get("CHROME")
    keep = args[args.index("--keep") + 1] if "--keep" in args else tempfile.mkdtemp(prefix="savetest_")
    settings = json.load(open(settings_file))
    ok = True

    def open_page(p, load=None):
        b = p.chromium.launch(executable_path=chrome, headless=True, args=[
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--allow-file-access-from-files", "--ignore-gpu-blocklist"])
        pg = b.new_page(viewport={"width": 480, "height": 320})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto("file://" + viewer)
        pg.wait_for_function("!document.getElementById('load')", timeout=900000, polling=1000)
        if load:
            with pg.expect_file_chooser() as fc:
                pg.click("#loadb")
            fc.value.set_files(load)
            pg.wait_for_timeout(2000)
        return b, pg, errors

    def save(pg, name):
        with pg.expect_download() as dl:
            pg.click("#save")
        path = os.path.join(keep, name)
        dl.value.save_as(path)
        return json.load(open(path))

    def set_input(pg, id_, value, kind="input"):
        """set a control as the user does (value, then its event), through the page's own handlers"""
        pg.evaluate("""([id, v, kind]) => { const e = document.getElementById(id);
            if (e.type === 'checkbox') e.checked = v; else e.value = v;
            e.dispatchEvent(new Event(kind === 'change' ? 'change' : 'input')); e.dispatchEvent(new Event('change')); }""",
                    [id_, value, kind])

    with sync_playwright() as p:
        # (a) the unchanged page
        b, pg, errs = open_page(p)
        a_saved = save(pg, "a_unchanged.json")
        b.close()
        ok &= compare("(a) unchanged page equals the settings file", settings, a_saved)
        if errs: print("  page errors:", *errs[:5]); ok = False

        # (b) a changed page: each control is set as the user does; the value the panel then shows is what must be saved
        READ = """() => { const o = {}; for (const id of ['s_br','s_w','s_m','s_rt','s_rr','s_od','s_po','op','rs','na','rq','e_st','c_d'])
                       o[id] = +document.getElementById(id).value; o.s_gl = document.getElementById('s_gl').checked; return o; }"""
        b, pg, errs = open_page(p)
        set_input(pg, "s_br", 1.23); set_input(pg, "s_w", 2.5); set_input(pg, "s_m", 0.001)
        set_input(pg, "s_rt", 2000000000); set_input(pg, "s_rr", 9)
        set_input(pg, "s_od", 45); set_input(pg, "s_po", 0.5)
        set_input(pg, "op", 0.25); set_input(pg, "rs", 0.3); set_input(pg, "na", 8); set_input(pg, "rq", 1.5)
        set_input(pg, "e_st", 250); set_input(pg, "c_d", 5000); set_input(pg, "s_gl", False, "change")
        pg.wait_for_timeout(800)
        shown = pg.evaluate(READ)
        b_saved = save(pg, "b_changed.json")
        b.close()
        print("  (b) the panel shows:", {k: v for k, v in shown.items()})
        want = {                                                    # saved key -> the value the panel shows
            "lrat_strands.brightness": shown["s_br"], "lrat_strands.width_px": shown["s_w"], "lrat_strands.min_lrat": shown["s_m"],
            "lrat_strands.glow": shown["s_gl"], "lrat_rule.seed_T": shown["s_rt"], "lrat_rule.radius_cells": shown["s_rr"],
            "lrat_strands.own_depth": shown["s_od"], "lrat_strands.plume_occlusion": shown["s_po"],
            "fields[0].opacity": shown["op"], "ray_step": shown["rs"], "passes": shown["na"], "render_scale": shown["rq"],
            "effects.see_through_km": shown["e_st"], "camera.distance_km": shown["c_d"],
        }
        b_ok = True
        for path, val in want.items():
            cur = b_saved
            for part in path.replace("[", ".").replace("]", "").split("."):
                cur = cur[int(part)] if isinstance(cur, list) else cur.get(part, "(absent)")
            same = (cur == val) if isinstance(val, bool) else abs(float(cur) - float(val)) <= 1e-9 * max(1.0, abs(float(val))) if not isinstance(cur, str) else False
            if not same:
                print(f"    {path}: panel shows {val}, saved {cur}")
            b_ok &= same
        # nothing else changed: every other key is as the settings file
        changed = {w.split("[")[0].split(".")[0] for w in want}
        for path, x, y in differences(settings, b_saved):
            top = path.split(".")[0].split("[")[0]
            if top in IGNORE_TOP or path.startswith(tuple(want)) or any(path.startswith(w) for w in ("lrat_strands", "lrat_rule")):
                continue
            if path in ("ray_step", "passes", "render_scale", "effects.see_through_km") or path == "camera.distance_km":
                continue
            print(f"    unexpected change: {path}: {x} -> {y}"); b_ok = False
        print(f"  (b) changed page saved as shown: {'PASS' if b_ok else 'FAIL'}")
        ok &= b_ok

        # (c) load the file from (b) into a fresh page: the panel shows the same values, and saving again gives the same file
        b, pg, errs = open_page(p, load=os.path.join(keep, "b_changed.json"))
        c_shown = pg.evaluate(READ)
        c_ui = all(c_shown[k] == shown[k] for k in shown)
        print(f"  (c) after loading, the panel shows: {c_shown}")
        c_saved = save(pg, "c_reloaded.json")
        b.close()
        c_ok = compare("(c) loading the file and saving again gives the same file", b_saved, c_saved)
        print(f"  (c) loading restores the panel: {'PASS' if c_ui else 'FAIL'}")
        ok &= c_ok and c_ui and not errs
    print("ALL PASS" if ok else "FAILED", f"(files in {keep})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
