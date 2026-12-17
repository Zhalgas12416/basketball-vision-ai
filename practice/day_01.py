r"""Day 1 | Exercise 7.3 | Map court points (metres) to image pixels.

To practise again, replace the three expressions with ... and solve in order.
Use the VS Code terminal at the project root on Windows:
    .\.venv\Scripts\python.exe .\practice\day_01.py
"""

import numpy as np


def project_points(points, H):
    """Return all three stages so you can inspect the maths as you go."""
    # Step 1. Each row is (X, Y). Attach a column of ones on the right.
    n = points.shape[0]              # Number of rows
    ones = np.ones((n, 1))           # (N, 1)
    points_h = np.concatenate((points, ones), axis=1)  # (N, 3)   rows [X, Y, 1]

    # Step 2. H acts on column vectors. Our points are stored as rows.
    projected_h = points_h @ H.T     # (N, 3)   rows [a, b, w]

    # Step 3. Divide each row's first two values by its own w.
    # All w values in this exercise are nonzero. Keep the divisor shaped (N, 1).
    pixels = projected_h[:, :2] / projected_h[:, 2:3]  # (N, 2)   rows [u, v]

    return points_h, projected_h, pixels


if __name__ == "__main__":
    # Synthetic example. These are the two points from the lecture.
    points = np.array([[2., 1.], [2., 3.]])     # (2, 2) in metres
    H = np.array([[100.,   0., 0.],
                  [  0., 100., 0.],
                  [  0.,   1., 1.]])          # (3, 3) court to image

    print("Court points (X, Y) in metres", points.shape)
    print(points)
    stages = project_points(points, H)

    # Reference values for checking your work by hand.
    expected = [
        np.array([[2., 1., 1.], [2., 3., 1.]]),
        np.array([[200., 100., 2.], [200., 300., 4.]]),
        np.array([[100., 50.], [50., 75.]]),
    ]
    for step, (result, target) in enumerate(zip(stages, expected), start=1):
        if result is ...:
            print(f"Your turn: replace ... in step {step}. Aim for shape {target.shape}.")
            break
        print(f"\nStep {step} | shape {np.shape(result)}")
        print(result)
        if np.shape(result) != target.shape:
            print(f"Check your axes. Expected shape {target.shape}.")
            break
        if not np.allclose(result, target):
            print("The shape is right. Compare the values with the example in the notes.")
            break
        print(f"Step {step} passed.")
    else:
        # More than two rows expose mistakes that a square (2, 2) array can hide.
        extra = np.array([[0., 0.], [1., 1.], [4., 3.], [2., 4.]])  # (4, 2)
        _, _, uv = project_points(extra, 5 * H)
        np.testing.assert_allclose(uv, [[0., 0.], [50., 50.], [100., 75.], [40., 80.]])
        print("All checks passed, including four points and a rescaled H.")
