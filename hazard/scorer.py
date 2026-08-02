from config import REAL_WIDTHS, FOCAL_LENGTH, DANGER_SCORES

def estimate_distance(class_name, pixel_width):
    if pixel_width == 0 or class_name not in REAL_WIDTHS:
        return None
    return (REAL_WIDTHS[class_name] * FOCAL_LENGTH) / pixel_width

def hazard_score(class_name, pixel_width):
    distance = estimate_distance(class_name, pixel_width)
    if not distance:
        return 0.0
    return DANGER_SCORES.get(class_name, 1) / distance

def aggregate_score(objects):
    return round(sum(hazard_score(cls, pw) for cls, pw in objects), 2)