"""Shared constants and conversions for the tests."""

# LAB cluster means the colour transforms default to, in real L*a*b* units
CLUSTER_1_LAB = (47.8, -0.75, 5.07)
CLUSTER_2_LAB = (46.92, 0.65, 6.97)


def lab_to_opencv(l_star, a_star, b_star):
    """convert real L*a*b* to the 8-bit encoding OpenCV uses"""
    return (l_star / 100 * 255, a_star + 128, b_star + 128)
