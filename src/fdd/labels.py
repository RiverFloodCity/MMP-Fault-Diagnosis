from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


LABELS_18 = [
    "Normal",
    "OADMPRLeak",
    "OADMPRStuck",
    "OABlockage",
    "VLVLeak_Heating",
    "VLVStuck_Heating",
    "VLVLeak_Cooling",
    "VLVStuck_Cooling",
    "SensorBias_RMTemp",
    "Fouling_Cooling_Airside",
    "Fouling_Cooling_Waterside",
    "Fouling_Heating_Airside",
    "Fouling_Heating_Waterside",
    "FilterRestriction",
    "FanOutletBlockage",
    "Control_CoolingReverse",
    "Control_HeatingReverse",
    "Control_Unstable",
]

LABEL_TO_ID = {name: i for i, name in enumerate(LABELS_18)}
ID_TO_LABEL = {i: name for name, i in LABEL_TO_ID.items()}

LABELS_10 = [
    "Normal",
    "Control",
    "OADMPR",
    "OABlockage",
    "Valve_Heating",
    "Valve_Cooling",
    "SensorBias",
    "Fouling",
    "FilterRestriction",
    "FanOutletBlockage",
]

LABEL_TO_ID_10 = {name: i for i, name in enumerate(LABELS_10)}
ID_TO_LABEL_10 = {i: name for name, i in LABEL_TO_ID_10.items()}

MAP_18_TO_10 = {
    "Normal": "Normal",
    "Control_CoolingReverse": "Control",
    "Control_HeatingReverse": "Control",
    "Control_Unstable": "Control",
    "OADMPRLeak": "OADMPR",
    "OADMPRStuck": "OADMPR",
    "OABlockage": "OABlockage",
    "VLVLeak_Heating": "Valve_Heating",
    "VLVStuck_Heating": "Valve_Heating",
    "VLVLeak_Cooling": "Valve_Cooling",
    "VLVStuck_Cooling": "Valve_Cooling",
    "SensorBias_RMTemp": "SensorBias",
    "Fouling_Cooling_Airside": "Fouling",
    "Fouling_Cooling_Waterside": "Fouling",
    "Fouling_Heating_Airside": "Fouling",
    "Fouling_Heating_Waterside": "Fouling",
    "FilterRestriction": "FilterRestriction",
    "FanOutletBlockage": "FanOutletBlockage",
}

LABELS_6 = [
    "Normal",
    "Control",
    "AirPath",
    "Valve",
    "SensorBias",
    "Fouling",
]

LABEL_TO_ID_6 = {name: i for i, name in enumerate(LABELS_6)}
ID_TO_LABEL_6 = {i: name for name, i in LABEL_TO_ID_6.items()}

MAP_18_TO_6 = {
    "Normal": "Normal",
    "Control_CoolingReverse": "Control",
    "Control_HeatingReverse": "Control",
    "Control_Unstable": "Control",
    "OADMPRLeak": "AirPath",
    "OADMPRStuck": "AirPath",
    "OABlockage": "AirPath",
    "FilterRestriction": "AirPath",
    "FanOutletBlockage": "AirPath",
    "VLVLeak_Heating": "Valve",
    "VLVStuck_Heating": "Valve",
    "VLVLeak_Cooling": "Valve",
    "VLVStuck_Cooling": "Valve",
    "SensorBias_RMTemp": "SensorBias",
    "Fouling_Cooling_Airside": "Fouling",
    "Fouling_Cooling_Waterside": "Fouling",
    "Fouling_Heating_Airside": "Fouling",
    "Fouling_Heating_Waterside": "Fouling",
}

LABELS_2 = [
    "Normal",
    "Fault",
]

LABEL_TO_ID_2 = {name: i for i, name in enumerate(LABELS_2)}
ID_TO_LABEL_2 = {i: name for name, i in LABEL_TO_ID_2.items()}

MAP_18_TO_2 = {
    "Normal": "Normal",
    "OADMPRLeak": "Fault",
    "OADMPRStuck": "Fault",
    "OABlockage": "Fault",
    "VLVLeak_Heating": "Fault",
    "VLVStuck_Heating": "Fault",
    "VLVLeak_Cooling": "Fault",
    "VLVStuck_Cooling": "Fault",
    "SensorBias_RMTemp": "Fault",
    "Fouling_Cooling_Airside": "Fault",
    "Fouling_Cooling_Waterside": "Fault",
    "Fouling_Heating_Airside": "Fault",
    "Fouling_Heating_Waterside": "Fault",
    "FilterRestriction": "Fault",
    "FanOutletBlockage": "Fault",
    "Control_CoolingReverse": "Fault",
    "Control_HeatingReverse": "Fault",
    "Control_Unstable": "Fault",
}


@dataclass(frozen=True)
class LabeledFile:
    path: Path
    label_name: str
    label_id: int


def infer_label_from_filename(filename: str) -> str:
    stem = filename[:-4] if filename.lower().endswith(".csv") else filename

    if stem in {"FCU_FaultFree", "Fault_free", "FaultFree"}:
        return "Normal"

    if stem.startswith("FCU_Control_"):
        suffix = stem.replace("FCU_Control_", "")
        if suffix == "CoolingReverse":
            return "Control_CoolingReverse"
        if suffix == "HeatingReverse":
            return "Control_HeatingReverse"
        if suffix == "Unstable":
            return "Control_Unstable"
        raise ValueError(f"Unknown control case: {filename}")

    if stem.startswith("FCU_OADMPRLeak_"):
        return "OADMPRLeak"
    if stem.startswith("FCU_OADMPRStuck_"):
        return "OADMPRStuck"
    if stem == "FCU_OABlockage":
        return "OABlockage"

    if stem.startswith("FCU_VLVLeak_Heating_"):
        return "VLVLeak_Heating"
    if stem.startswith("FCU_VLVStuck_Heating_"):
        return "VLVStuck_Heating"
    if stem.startswith("FCU_VLVLeak_Cooling_"):
        return "VLVLeak_Cooling"
    if stem.startswith("FCU_VLVStuck_Cooling_"):
        return "VLVStuck_Cooling"

    if stem.startswith("FCU_SensorBias_RMTemp_"):
        return "SensorBias_RMTemp"

    if stem.startswith("FCU_Fouling_Cooling_Airside_"):
        return "Fouling_Cooling_Airside"
    if stem.startswith("FCU_Fouling_Cooling_Waterside_"):
        return "Fouling_Cooling_Waterside"
    if stem.startswith("FCU_Fouling_Heating_Airside_"):
        return "Fouling_Heating_Airside"
    if stem.startswith("FCU_Fouling_Heating_Waterside_"):
        return "Fouling_Heating_Waterside"

    if stem.startswith("FCU_FilterRestriction_"):
        return "FilterRestriction"
    if stem == "FCU_FanOutletBlockage":
        return "FanOutletBlockage"

    raise ValueError(f"Cannot infer label from filename: {filename}")


def infer_label_10_from_filename(filename: str) -> str:
    label_18 = infer_label_from_filename(filename)
    return MAP_18_TO_10[label_18]


def infer_label_6_from_filename(filename: str) -> str:
    label_18 = infer_label_from_filename(filename)
    return MAP_18_TO_6[label_18]


def infer_label_2_from_filename(filename: str) -> str:
    label_18 = infer_label_from_filename(filename)
    return MAP_18_TO_2[label_18]


def infer_case_label_from_filename(filename: str) -> str:
    stem = filename[:-4] if filename.lower().endswith(".csv") else filename
    if not stem:
        raise ValueError(f"Empty filename: {filename}")
    return stem


def build_case_label_maps(filenames: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    labels = [infer_case_label_from_filename(fn) for fn in filenames]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate labels detected in case scheme (duplicate filenames/stems).")
    label_to_id = {name: i for i, name in enumerate(sorted(labels))}
    id_to_label = {i: name for name, i in label_to_id.items()}
    return label_to_id, id_to_label


# Backward-compatible aliases for the old FCU-specific 49-case naming.
infer_case49_label_from_filename = infer_case_label_from_filename
build_case49_label_maps = build_case_label_maps
