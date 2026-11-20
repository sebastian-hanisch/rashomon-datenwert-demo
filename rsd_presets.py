"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import rsd_constants as C


def _bool(text):
    if str(text).lower() in ("true", "1", "ja"):
        return True
    if str(text).lower() in ("false", "0", "nein"):
        return False
    raise ValueError(text)


def _liste(text):
    return [t for t in str(text).split(",") if t]


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: object
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None      # bei Auswahlreglern die erlaubten Werte; `alt` ist ein anderer gültiger Wert (für Tests und die Hervorhebung)
    multi: bool = False               # Mehrfachauswahl: Wert ist eine Liste aus `options`

    @property
    def alt(self):
        if self.multi:
            return list(self.options[:2])
        if self.options is not None:
            return next(o for o in self.options if o != self.default)
        return self.hi if self.default != self.hi else self.lo


SETTING_SPECS = {
    "tol_select": SettingSpec("tol", int, C.DEFAULT_TOL, options=C.TOL_PROZENT),
    "hist_slider": SettingSpec("hist", int, C.DEFAULT_HIST, 0, C.N_HIST - 1),
    "krit_radio": SettingSpec("krit", str, C.KRITERIEN[0], options=C.KRITERIEN),
    "wicht_radio": SettingSpec("wicht", str, C.WICHTIGKEITEN[0], options=C.WICHTIGKEITEN),
    "lin_toggle": SettingSpec("lin", _bool, True, options=(False, True)),
    "klassen_multi": SettingSpec("klassen", _liste, list(C.KLASSEN), options=C.KLASSEN, multi=True),
    "modell_select": SettingSpec("modell", str, "nn1", options=C.MODELLE_A),
    "m_select": SettingSpec("m", int, C.DEFAULT_M, options=C.MS),
    "train_slider": SettingSpec("train", int, C.DEFAULT_TRAIN, C.TRAIN_MIN, C.TRAIN_MAX),
    "shift_radio": SettingSpec("shift", str, C.SHIFTS[0], options=C.SHIFTS),
    "modell_b_radio": SettingSpec("modellb", str, "nn1", options=C.MODELLE_B),
    "n_punkte_radio": SettingSpec("npunkte", int, 12, options=C.N_SCHAETZER),
    "k_select": SettingSpec("k", int, 30, options=C.K_WERTE),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
}
PRESET_KEYS = {
    "tol": "tol_select", "hist": "hist_slider", "krit": "krit_radio", "wicht": "wicht_radio", "lin": "lin_toggle", "klassen": "klassen_multi", "modell": "modell_select", "m": "m_select",
    "train": "train_slider", "shift": "shift_radio", "modell_b": "modell_b_radio", "n_punkte": "n_punkte_radio", "k": "k_select", "seed": "seed_input",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = list(spec.default) if spec.multi else spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt bzw. auf erlaubte Werte geprüft."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.multi:
                value = [v for v in value if v in spec.options]
                if not value:
                    continue
            elif spec.options is not None:
                if value not in spec.options:
                    continue
            else:
                if spec.lo is not None:
                    value = max(spec.lo, value)
                if spec.hi is not None:
                    value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = ",".join(value) if isinstance(value, list) else str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        spec = SETTING_SPECS[state_key]
        st.session_state[state_key] = C.PRESETS[name].get(key, list(spec.default) if spec.multi else spec.default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State.
    Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS, dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
