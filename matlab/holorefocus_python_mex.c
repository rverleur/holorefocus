/*
 * Forward the complete holorefocus_python MATLAB API through a MEX entry point.
 * This is an overhead comparison adapter: it does not compile Python, embed
 * another interpreter, own Python objects, or bypass MATLAB's Python bridge.
 * Both entry points share the persistent registry in holorefocus_python.m.
 */
#include "mex.h"

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    mxArray *inputs[50];
    mxArray *exception;
    int index;

    if (nrhs > 50 || nlhs > 50) {
        mexErrMsgIdAndTxt("holorefocus:ArgumentLimit",
                         "MATLAB forwarding supports at most 50 arguments.");
    }
    /* Borrow the existing mxArrays; no array payload is copied here. */
    for (index = 0; index < nrhs; ++index) {
        inputs[index] = (mxArray *)prhs[index];
    }
    exception = mexCallMATLABWithTrap(nlhs, plhs, nrhs, inputs,
                                     "holorefocus_python");
    if (exception != NULL) {
        /* A trapped MException is not a MATLAB catch variable: use throw,
         * which preserves its identifier/cause, rather than rethrow. */
        mexCallMATLAB(0, NULL, 1, &exception, "throw");
        mxDestroyArray(exception);
        mexErrMsgIdAndTxt("holorefocus:ForwardingError",
                         "The MATLAB Python adapter failed.");
    }
}
