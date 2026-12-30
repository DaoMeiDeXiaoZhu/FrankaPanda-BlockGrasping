"""Two identity-independent, pad-local MuJoCo touch channels for Franka Panda."""
from xml.etree import ElementTree as ET
import numpy as np

SIDES = ("left", "right")
# Envelope of fingertip_pad_collision_1..5 on the local x-z plane.
# This nominal area does not estimate the instantaneous contact patch.
AREA_M2 = 0.017 * 0.017


def add_touch(xml):
    """Return MJCF with an invisible touch volume around each finger pad."""
    root = ET.fromstring(xml)
    sensors = root.find("sensor")
    if sensors is None:
        sensors = ET.SubElement(root, "sensor")
    for side in SIDES:
        finger = root.find(f".//body[@name='{side}_finger']")
        if finger is None:
            raise ValueError(f"Missing {side}_finger")
        site = f"{side}_pad_zone"
        if root.find(f".//site[@name='{site}']") is not None:
            raise ValueError(f"Duplicate pad site {site}")
        # The pads cover +/-8.5 mm in x and 36..53 mm in z, both in finger
        # coordinates. Include a small tolerance for compliant penetration.
        ET.SubElement(finger, "site", name=site, type="box",
                      pos="0 0.0045 0.0445", size="0.009 0.006 0.009",
                      rgba="0 0 0 0")
        ET.SubElement(sensors, "touch", name=f"{side}_pad_touch", site=site)
    return ET.tostring(root, encoding="unicode")


def read_force(d):
    """Left/right total normal load in N from any object touching the pads."""
    return np.maximum(0.0, [d.sensor("left_pad_touch").data[0],
                            d.sensor("right_pad_touch").data[0]])


def read_pressure(d):
    """Nominal, pad-averaged pressure in Pa, left then right."""
    return read_force(d) / AREA_M2
