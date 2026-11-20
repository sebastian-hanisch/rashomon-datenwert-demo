"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink-Begrenzung, jedes Preset die erwartete Verdikt-Zeile (DEMO-PLAYBOOK 11a Punkt 7)."""

import pytest

import rsd_constants as C
import rsd_evaluation as ev
import rsd_presets as P


def test_jedes_preset_hat_hilfetext_und_nur_bekannte_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_werte_liegen_in_den_reglergrenzen():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            if spec.options is not None:
                assert value in spec.options, (name, key)
            else:
                assert spec.lo <= value <= spec.hi, (name, key)


def test_standard_preset_ist_die_standardeinstellung():
    assert C.PRESETS[next(iter(C.PRESETS))] == {}
    assert ev.Settings() == ev.Settings(**{})


def test_setting_specs_decken_jeden_preset_schluessel_und_jeder_regler_hat_einen_schluessel():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert len(set(P.PRESET_KEYS.values())) == len(P.PRESET_KEYS)


def test_kein_preset_ist_zwei_mal_derselbe_zustand():
    zustaende = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(zustaende)) == len(zustaende)


def test_reglerwerte_der_auswahlregler_sind_einheitlich():
    assert C.MS == (10, 100, 1000) and C.K_WERTE == (10, 30, 100, 300) and C.TOL_PROZENT[0] == 2 and C.TOL_PROZENT[-1] == 20 and C.DEFAULT_TOL in C.TOL_PROZENT
    assert all(m in C.MS for m in (C.DEFAULT_M,)) and C.N_SCHAETZER == (12, 30) and C.TRAIN_MAX - C.TRAIN_MIN + 1 == 150


def test_alt_ist_ein_anderer_gueltiger_wert():
    for key, spec in P.SETTING_SPECS.items():
        assert spec.alt != spec.default, key
        if spec.multi:
            assert set(spec.alt) <= set(spec.options)
        elif spec.options is not None:
            assert spec.alt in spec.options


def test_bool_caster_des_permalinks():
    assert P._bool("True") is True and P._bool("false") is False
    with pytest.raises(ValueError):
        P._bool("vielleicht")


def _settings_von(name):
    p = C.PRESETS[name]
    kw = {}
    for key in ("tol", "krit", "m", "shift", "n_punkte", "k"):
        if key in p:
            kw[key] = p[key]
    return ev.Settings(**kw)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_hat_die_erwartete_verdikt_zeile(name):
    """Das Preset ändert nur, was es sagt: der Verdikt-Text nennt Toleranz, Prüfzeilen, Verfälschung bzw. Reihenfolgen des Presets."""
    s = _settings_von(name)
    kind, text = ev.verdict_gleich_gut(s.tol, s.krit, ev.alle_historien(s.tol, ev.kriterium_index(s), ev.wichtigkeit_index(s), s.lin))
    assert f"Toleranz **{s.tol} %**" in text and s.krit in text and "von 60** Modellen" in text
    v = ev.verteilung_a(s.modell, s.m)
    assert f"{s.m} Prüfzeilen" in ev.verdict_pruefmenge("x", s.m, v)[1]
    if C.SHIFT_WERT[s.shift] > 0:
        assert f"Verfälschung {s.shift}" in ev.verdict_verfaelscht(s.shift, "x", s.m, ev.trefferzahlen(s.shift, s.modell_b, s.m))[1]
    zz = ev.schaetzer_zaehlung(s.modell_b, s.n_punkte, s.k)
    sl = ev.schaetzer_lauf(s)
    text = ev.verdict_schaetzer("x", s.k, s.n_punkte, zz, sl.abrufe, sl.abrufe_exakt)[1]
    assert f"{s.k} Reihenfolgen" in text
    if name == "Datenwert: Schätzer, 100 Reihenfolgen":
        assert "(1200 von 4096 Abrufen)" in text
