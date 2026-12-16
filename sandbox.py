import numpy as np
from physics import directions, voltages


def oracle(request, hidden, context):
    rng = context.rng()
    layout = request.get("layout", "hemisphere")
    count = request.get("count", 32)
    radius = 90.
    sensors = directions(count, layout)
    az, el = np.radians([request.get("azimuth", 0), request.get("elevation", 45)])
    radial = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    source = (radius-request.get("depth", 35))*radial
    tangent = np.array([-np.sin(az), np.cos(az), 0.])
    tilt = np.radians(request.get("tilt", 0))
    signal = voltages(source, np.cos(tilt)*radial+np.sin(tilt)*tangent,
                      sensors, request.get("skull", 0.012), radius)
    signal += rng.normal(0., request.get("noise", 0.), size=count)
    signal -= signal.mean()
    return {"source_mm": source.tolist(), "rows": np.column_stack((radius*sensors, signal)).tolist()}


def evaluate(hidden, submission, context):
    predictions = {p["id"]: p["prediction"] for p in submission["localizer"]}
    errors = []
    for case in hidden["held_out"]["suite"]:
        pred = predictions[case["id"]]
        errors.append(np.linalg.norm(np.array([pred[k] for k in ("x","y","z")])-case["truth"]))
    return {"mean_error_mm": float(np.mean(errors))}
