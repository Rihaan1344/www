from ulab import numpy as np  # type: ignore
from esp_autograd import Spyder

# Spyder / ulab compatibility test suite.
#
# Run on the ESP32:
#     mpremote run autograd_test.py
#
# Important scope notes:
# - Gradient checks use array-valued outputs because the current Spyder
#   implementation does not reliably support 0-D scalar gradient buffers.
# - Scalar-valued operations (e.g. vector @ vector, sum(), x[0, 0]) are
#   still forward-tested.
# - The finite-difference checker validates d(sum(output))/dx, matching
#   retrace()'s all-ones output-gradient seed.


EPS = 1e-2
TOL = 5e-2
FORWARD_TOL = 1e-4

PASSED = 0
FAILED = 0


def max_abs_error(a, b):
    """Maximum absolute elementwise difference; avoids np.abs/np.max."""
    diff = a - b

    if isinstance(diff, np.ndarray):
        flat = diff.flatten()
        error = 0.0
        for i in range(flat.size):
            value = abs(float(flat[i]))
            if value > error:
                error = value
        return error

    return abs(float(diff))


def evaluate_sum(fn):
    """Return sum(fn().data) as a Python float."""
    data = fn().data
    if isinstance(data, np.ndarray):
        return float(np.sum(data))
    return float(data)


def numerical_grad(x, fn, eps=EPS):
    """Central finite-difference gradient for 1-D or 2-D x."""
    grad = np.zeros(x.shape)

    if x.ndim == 1:
        for i in range(x.shape[0]):
            original = x.data[i]
            try:
                x.data[i] = original + eps
                plus = evaluate_sum(fn)

                x.data[i] = original - eps
                minus = evaluate_sum(fn)
            finally:
                x.data[i] = original

            grad[i] = (plus - minus) / (2.0 * eps)

    elif x.ndim == 2:
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                original = x.data[i, j]
                try:
                    x.data[i, j] = original + eps
                    plus = evaluate_sum(fn)

                    x.data[i, j] = original - eps
                    minus = evaluate_sum(fn)
                finally:
                    x.data[i, j] = original

                grad[i, j] = (plus - minus) / (2.0 * eps)

    else:
        raise ValueError("Gradient checker supports 1-D and 2-D inputs")

    return grad


def gradcheck(name, fn, x, eps=EPS, tol=TOL):
    global PASSED, FAILED

    try:
        out = fn()

        if not isinstance(out.data, np.ndarray) or out.data.ndim == 0:
            raise ValueError(
                "Gradient check requires an array-valued output; "
                "use forwardcheck for scalar-valued outputs"
            )

        out.retrace()

        analytical = x.grad
        numerical = numerical_grad(x, fn, eps)
        error = max_abs_error(analytical, numerical)
        passed = error < tol

        if passed:
            PASSED += 1
        else:
            FAILED += 1

        print("[{}] {} | max error: {}".format(
            "PASS" if passed else "FAIL", name, error
        ))

        if not passed:
            print("  Analytical:", analytical)
            print("  Numerical: ", numerical)

        return passed

    except Exception as e:
        FAILED += 1
        print("[ERROR] {}: {}".format(name, e))
        return False


def forwardcheck(name, actual, expected, tol=FORWARD_TOL):
    global PASSED, FAILED

    try:
        error = max_abs_error(actual, expected)
        passed = error < tol

        if passed:
            PASSED += 1
        else:
            FAILED += 1

        print("[{}] {} | max error: {}".format(
            "PASS" if passed else "FAIL", name, error
        ))
        if not passed:
            print("  Actual:  ", actual)
            print("  Expected:", expected)

        return passed

    except Exception as e:
        FAILED += 1
        print("[ERROR] {}: {}".format(name, e))
        return False


def section(name):
    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)


def test_forward():
    section("FORWARD OPERATIONS")
    x = Spyder(np.array([[2.0, 3.0], [4.0, 5.0]]))

    forwardcheck("Power", (x ** 2).data,
                 np.array([[4.0, 9.0], [16.0, 25.0]]))
    forwardcheck("Addition", (x + 2).data,
                 np.array([[4.0, 5.0], [6.0, 7.0]]))
    forwardcheck("Subtraction", (x - 2).data,
                 np.array([[0.0, 1.0], [2.0, 3.0]]))
    forwardcheck("Reverse subtraction", (10 - x).data,
                 np.array([[8.0, 7.0], [6.0, 5.0]]))
    forwardcheck("Multiplication", (x * 2).data,
                 np.array([[4.0, 6.0], [8.0, 10.0]]))
    forwardcheck("Division", (x / 2).data,
                 np.array([[1.0, 1.5], [2.0, 2.5]]))
    forwardcheck("Reverse division", (12 / x).data,
                 np.array([[6.0, 4.0], [3.0, 2.4]]))
    forwardcheck("Negation", (-x).data,
                 np.array([[-2.0, -3.0], [-4.0, -5.0]]))


def test_elementwise_gradients():
    section("ELEMENTWISE GRADIENTS")
    x = Spyder(np.array([
        [1.2, 2.3, 3.4],
        [4.5, 5.6, 6.7]
    ]))

    gradcheck("Power", lambda: x ** 3, x)
    gradcheck("Addition by constant", lambda: x + 3, x)
    gradcheck("Subtraction by constant", lambda: x - 3, x)
    gradcheck("Multiplication by constant", lambda: x * 3, x)
    gradcheck("Division by constant", lambda: x / 3, x)
    gradcheck("Negation", lambda: -x, x)
    gradcheck("Reciprocal", lambda: x ** -1, x)


def test_broadcasting():
    section("BROADCASTING")
    x = Spyder(np.array([
        [1.2, 2.3, 3.4],
        [4.5, 5.6, 6.7]
    ]))
    vector = Spyder(np.array([1.0, 2.0, 3.0]))
    column = Spyder(np.array([[2.0], [3.0]]))

    gradcheck("Vector add: matrix gradient", lambda: x + vector, x)
    gradcheck("Vector add: vector gradient", lambda: x + vector, vector)
    gradcheck("Vector multiply: matrix gradient", lambda: x * vector, x)
    gradcheck("Vector multiply: vector gradient", lambda: x * vector, vector)

    gradcheck("Column add: matrix gradient", lambda: x + column, x)
    gradcheck("Column add: column gradient", lambda: x + column, column)
    gradcheck("Column multiply: matrix gradient", lambda: x * column, x)
    gradcheck("Column multiply: column gradient", lambda: x * column, column)

    # Test Python-scalar broadcasting. The scalar is a constant, not a
    # Spyder leaf, because 0-D gradient buffers are not yet supported.
    gradcheck("Python scalar multiplication", lambda: x * 2.0, x)
    gradcheck("Python scalar addition", lambda: x + 2.0, x)


def test_matmul():
    section("MATRIX MULTIPLICATION")

    # 1-D @ 1-D produces a scalar: forward test only.
    a = Spyder(np.array([1.0, 2.0, 3.0]))
    b = Spyder(np.array([4.0, 5.0, 6.0]))
    forwardcheck("1D @ 1D scalar output", (a @ b).data, 32.0)

    # 2-D @ 1-D -> 1-D
    a = Spyder(np.array([[1.0, 2.0, 3.0],
                         [4.0, 5.0, 6.0]]))
    b = Spyder(np.array([2.0, 3.0, 4.0]))
    forwardcheck("2D @ 1D forward", (a @ b).data,
                 np.array([20.0, 47.0]))
    gradcheck("2D @ 1D: left gradient", lambda: a @ b, a)
    gradcheck("2D @ 1D: right gradient", lambda: a @ b, b)

    # 1-D @ 2-D -> 1-D
    a = Spyder(np.array([1.0, 2.0, 3.0]))
    b = Spyder(np.array([[2.0, 3.0],
                         [4.0, 5.0],
                         [6.0, 7.0]]))
    forwardcheck("1D @ 2D forward", (a @ b).data,
                 np.array([28.0, 34.0]))
    gradcheck("1D @ 2D: left gradient", lambda: a @ b, a)
    gradcheck("1D @ 2D: right gradient", lambda: a @ b, b)

    # 2-D @ 2-D -> 2-D
    a = Spyder(np.array([[1.0, 2.0, 3.0],
                         [4.0, 5.0, 6.0]]))
    b = Spyder(np.array([[2.0, 3.0],
                         [4.0, 5.0],
                         [6.0, 7.0]]))
    forwardcheck("2D @ 2D forward", (a @ b).data,
                 np.array([[28.0, 34.0], [64.0, 79.0]]))
    gradcheck("2D @ 2D: left gradient", lambda: a @ b, a)
    gradcheck("2D @ 2D: right gradient", lambda: a @ b, b)


def test_reductions():
    section("REDUCTIONS")
    x = Spyder(np.array([
        [1.2, 2.3, 3.4],
        [4.5, 5.6, 6.7]
    ]))

    # Scalar outputs are forward-tested, not gradient-checked.
    forwardcheck("Sum all", x.sum().data, 23.7, tol=1e-3)
    forwardcheck("Mean all", x.mean().data, 3.95, tol=1e-3)
    forwardcheck("Max all", x.max().data, 6.7, tol=1e-4)

    gradcheck("Sum axis 0", lambda: x.sum(axis=0), x)
    gradcheck("Sum axis 1", lambda: x.sum(axis=1), x)
    gradcheck("Sum axis 0 keepdims",
              lambda: x.sum(axis=0, keepdims=True), x)
    gradcheck("Sum axis 1 keepdims",
              lambda: x.sum(axis=1, keepdims=True), x)

    gradcheck("Mean axis 0", lambda: x.mean(axis=0), x)
    gradcheck("Mean axis 1", lambda: x.mean(axis=1), x)

    # All maxima are unique along the reduced axes in this test.
    gradcheck("Max axis 0", lambda: x.max(axis=0), x)
    gradcheck("Max axis 1", lambda: x.max(axis=1), x)


def test_activations():
    section("ACTIVATIONS")
    x = Spyder(np.array([
        [-2.3, -1.2, 0.4],
        [1.5, 2.1, 3.2]
    ]))

    gradcheck("ReLU", lambda: x.relu(), x)
    gradcheck("Sigmoid", lambda: x.sigmoid(), x)
    gradcheck("Exp", lambda: x.exp(), x)

    positive = Spyder(np.array([
        [0.2, 0.5, 1.2],
        [1.5, 2.1, 3.2]
    ]))
    gradcheck("Log (positive inputs)", lambda: positive.log(), positive)


def test_indexing():
    section("INDEXING")
    x = Spyder(np.array([
        [1.2, 2.3, 3.4],
        [4.5, 5.6, 6.7]
    ]))

    # Scalar indexing produces a scalar output: forward test only.
    forwardcheck("Single element", x[0, 1].data, 2.3)

    gradcheck("Row indexing", lambda: x[0], x)
    gradcheck("Column slicing", lambda: x[:, 1], x)


def test_graph_integrity():
    section("COMPUTATIONAL GRAPH INTEGRITY")
    x = Spyder(np.array([1.5, 2.5, 3.5]))

    gradcheck("Repeated parent", lambda: x * x + x, x)
    gradcheck("Shared intermediate", lambda: (x * x) + (x * 3), x)
    gradcheck("Nested operations",
              lambda: ((x ** 2) * 3 + x).sigmoid(), x)
    gradcheck("Repeated intermediate",
              lambda: (x * 2) + (x * 2), x)


def test_retrace():
    section("RETRACE")
    x = Spyder(np.array([2.0, 3.0, 4.0]))
    y = x ** 2 + 3 * x

    y.retrace()
    first = x.grad

    y.retrace()
    second = x.grad

    expected = np.array([7.0, 9.0, 11.0])
    forwardcheck("Retrace first pass", first, expected)
    forwardcheck("Retrace second pass", second, expected)


def run_all_tests():
    global PASSED, FAILED
    PASSED = 0
    FAILED = 0

    tests = [
        test_forward,
        test_elementwise_gradients,
        test_broadcasting,
        test_matmul,
        test_reductions,
        test_activations,
        test_indexing,
        test_graph_integrity,
        test_retrace
    ]

    for test in tests:
        try:
            test()
        except Exception as e:
            FAILED += 1
            print("[SECTION ERROR] {}: {}".format(test.__name__, e))

    print("\n" + "=" * 45)
    print("FINAL RESULTS")
    print("=" * 45)
    print("Passed:", PASSED)
    print("Failed:", FAILED)
    print("Total: ", PASSED + FAILED)

    if FAILED == 0:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED - inspect the first failing test.")


if __name__ == "__main__":
    run_all_tests()
