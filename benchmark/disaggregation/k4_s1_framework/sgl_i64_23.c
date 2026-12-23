/* Fast Python list[int] validation and native int64 packing for SGLang.
 * Handle exact built-ins only. All other objects use the caller's old path.
 * CPython GIL held for the whole read. No cached pointers across calls.
 */
/* prepare can run on the host while serving uses the 3.10 container. */
#define Py_LIMITED_API 0x030A0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>
_Static_assert(CHAR_BIT == 8 && sizeof(long long) == 8, "requires 64 bit q");
static int scan(PyObject *obj, char *dst) {
    if (!PyList_CheckExact(obj)) return 0;
    Py_ssize_t n = PyList_Size(obj);
    for (Py_ssize_t i=0; i<n; ++i) {
        PyObject *item = PyList_GetItem(obj, i);
        if (!item) return -1;
        if (!PyLong_CheckExact(item)) return 0;
        int overflow = 0;
        long long value = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (overflow) return 0;
        if (value == -1 && PyErr_Occurred()) return -1;
        if (dst) memcpy(dst+i*sizeof(value), &value, sizeof(value));
    }
    return 1;
}
static PyObject *exact(PyObject *self, PyObject *obj) {
    int ok = scan(obj, NULL);
    if (ok < 0) return NULL;
    return PyBool_FromLong(ok);
}
static PyObject *pack(PyObject *self, PyObject *obj) {
    if (!PyList_CheckExact(obj)) Py_RETURN_NONE;
    const Py_ssize_t n = PyList_Size(obj);
    if (n > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(long long)) Py_RETURN_NONE;
    PyObject *bytes = PyBytes_FromStringAndSize(NULL, n*(Py_ssize_t)sizeof(long long));
    if (!bytes) return NULL;
    char *dst = PyBytes_AsString(bytes);
    if (!dst) {
        Py_DECREF(bytes);
        return NULL;
    }
    int ok = scan(obj, dst);
    if (ok == 1) return bytes;
    Py_DECREF(bytes);
    if (ok < 0) return NULL;
    Py_RETURN_NONE;
}
static PyMethodDef methods[] = {
    {"is_exact", exact, METH_O, "Exact Python list of in-range, built-in int."},
    {"pack_bytes", pack, METH_O, "Return native q bytes or None on fallback."},
    {NULL,NULL,0,NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_sgl_i64_23", NULL, -1, methods,
    NULL, NULL, NULL, NULL
};
PyMODINIT_FUNC PyInit__sgl_i64_23(void) { return PyModule_Create(&module); }
