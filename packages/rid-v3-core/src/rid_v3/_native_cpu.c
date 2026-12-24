#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stddef.h>
#include <stdlib.h>

static int
copy_numeric_sequence(PyObject *source, Py_ssize_t expected, double **output,
                     const char *argument_name)
{
    PyObject *sequence = PySequence_Fast(
        source, "native kernel operands must be finite-length sequences");
    if (sequence == NULL) {
        return -1;
    }

    Py_ssize_t length = PySequence_Fast_GET_SIZE(sequence);
    if (length != expected) {
        PyErr_Format(PyExc_ValueError,
                     "%s has %zd values; expected %zd",
                     argument_name, length, expected);
        Py_DECREF(sequence);
        return -1;
    }

    size_t allocation_count = (size_t)(length > 0 ? length : 1);
    if (allocation_count > ((size_t)-1) / sizeof(double)) {
        PyErr_NoMemory();
        Py_DECREF(sequence);
        return -1;
    }
    double *values = (double *)PyMem_Malloc(allocation_count * sizeof(double));
    if (values == NULL) {
        PyErr_NoMemory();
        Py_DECREF(sequence);
        return -1;
    }

    PyObject **items = PySequence_Fast_ITEMS(sequence);
    for (Py_ssize_t index = 0; index < length; ++index) {
        values[index] = PyFloat_AsDouble(items[index]);
        if (PyErr_Occurred()) {
            PyMem_Free(values);
            Py_DECREF(sequence);
            return -1;
        }
    }

    Py_DECREF(sequence);
    *output = values;
    return 0;
}

static PyObject *
rid_native_dot(PyObject *self, PyObject *args)
{
    PyObject *left_object;
    PyObject *right_object;
    if (!PyArg_ParseTuple(args, "OO:dot", &left_object, &right_object)) {
        return NULL;
    }

    PyObject *left_sequence = PySequence_Fast(
        left_object, "left dot operand must be a sequence");
    if (left_sequence == NULL) {
        return NULL;
    }
    Py_ssize_t count = PySequence_Fast_GET_SIZE(left_sequence);
    PyObject *right_sequence = PySequence_Fast(
        right_object, "right dot operand must be a sequence");
    if (right_sequence == NULL) {
        Py_DECREF(left_sequence);
        return NULL;
    }
    if (PySequence_Fast_GET_SIZE(right_sequence) != count) {
        PyErr_SetString(PyExc_ValueError, "dot operands must have equal lengths");
        Py_DECREF(left_sequence);
        Py_DECREF(right_sequence);
        return NULL;
    }

    double *left = NULL;
    double *right = NULL;
    int left_status = copy_numeric_sequence(
        left_sequence, count, &left, "left");
    int right_status = left_status == 0
        ? copy_numeric_sequence(right_sequence, count, &right, "right") : -1;
    Py_DECREF(left_sequence);
    Py_DECREF(right_sequence);
    if (left_status != 0 || right_status != 0) {
        PyMem_Free(left);
        PyMem_Free(right);
        return NULL;
    }

    double total = 0.0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t index = 0; index < count; ++index) {
        total += left[index] * right[index];
    }
    Py_END_ALLOW_THREADS
    PyMem_Free(left);
    PyMem_Free(right);
    return PyFloat_FromDouble(total);
}

static PyObject *
rid_native_matmul(PyObject *self, PyObject *args)
{
    PyObject *left_object;
    PyObject *right_object;
    Py_ssize_t rows;
    Py_ssize_t inner;
    Py_ssize_t columns;
    if (!PyArg_ParseTuple(args, "OOnnn:matmul", &left_object, &right_object,
                          &rows, &inner, &columns)) {
        return NULL;
    }
    if (rows < 0 || inner < 0 || columns < 0) {
        PyErr_SetString(PyExc_ValueError, "matmul dimensions must be non-negative");
        return NULL;
    }
    if ((inner != 0 && rows > PY_SSIZE_T_MAX / inner) ||
        (columns != 0 && inner > PY_SSIZE_T_MAX / columns) ||
        (columns != 0 && rows > PY_SSIZE_T_MAX / columns)) {
        PyErr_SetString(PyExc_OverflowError, "matmul dimensions exceed platform limits");
        return NULL;
    }
    Py_ssize_t left_count = rows * inner;
    Py_ssize_t right_count = inner * columns;
    Py_ssize_t output_count = rows * columns;

    double *left = NULL;
    double *right = NULL;
    if (copy_numeric_sequence(left_object, left_count, &left, "left") != 0) {
        return NULL;
    }
    if (copy_numeric_sequence(right_object, right_count, &right, "right") != 0) {
        PyMem_Free(left);
        return NULL;
    }

    size_t output_allocation_count = (size_t)(output_count > 0 ? output_count : 1);
    if (output_allocation_count > ((size_t)-1) / sizeof(double)) {
        PyErr_NoMemory();
        PyMem_Free(left);
        PyMem_Free(right);
        return NULL;
    }
    double *output = (double *)PyMem_Malloc(output_allocation_count * sizeof(double));
    if (output == NULL) {
        PyErr_NoMemory();
        PyMem_Free(left);
        PyMem_Free(right);
        return NULL;
    }

    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t row = 0; row < rows; ++row) {
        for (Py_ssize_t column = 0; column < columns; ++column) {
            double total = 0.0;
            for (Py_ssize_t index = 0; index < inner; ++index) {
                total += left[row * inner + index] *
                         right[index * columns + column];
            }
            output[row * columns + column] = total;
        }
    }
    Py_END_ALLOW_THREADS

    PyObject *result = PyList_New(output_count);
    if (result == NULL) {
        PyMem_Free(left);
        PyMem_Free(right);
        PyMem_Free(output);
        return NULL;
    }
    for (Py_ssize_t index = 0; index < output_count; ++index) {
        PyObject *value = PyFloat_FromDouble(output[index]);
        if (value == NULL) {
            Py_DECREF(result);
            PyMem_Free(left);
            PyMem_Free(right);
            PyMem_Free(output);
            return NULL;
        }
        PyList_SET_ITEM(result, index, value);
    }

    PyMem_Free(left);
    PyMem_Free(right);
    PyMem_Free(output);
    return result;
}

static PyMethodDef rid_native_methods[] = {
    {"dot", rid_native_dot, METH_VARARGS,
     "Compute a float64 dot product over two sequences."},
    {"matmul", rid_native_matmul, METH_VARARGS,
     "Compute a float64 row-major rank-two matrix product."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef rid_native_module = {
    PyModuleDef_HEAD_INIT,
    "_native_cpu",
    "Optional RID-owned native CPU kernels.",
    -1,
    rid_native_methods
};

PyMODINIT_FUNC
PyInit__native_cpu(void)
{
    return PyModule_Create(&rid_native_module);
}
