"""Parallel backends"""

# Authors: Blake Caldwell <blake_caldwell@brown.edu>
#          Mainak Jas <mainakjas@gmail.com>

import os
import sys
import re
import shlex
import pickle
import base64
import time
from warnings import warn
from subprocess import Popen, PIPE, TimeoutExpired
from queue import Queue, Empty
from threading import Thread, Event
from pathlib import Path
from importlib.metadata import PackageNotFoundError, distribution

from typing import Union

from .cell_response import CellResponse
from .dipole import Dipole
from .network_builder import _simulate_single_trial

_BACKEND = None


def _thread_handler(event, out, queue):
    while not event.is_set():
        line = out.readline()
        if line == "":
            break
        queue.put(line)


def _gather_trial_data(sim_data, net, n_trials, postproc, baseline_correction):
    """Arrange data by trial; to be called after ``<Backend>.simulate``

    Parameters
    ----------
    sim_data : list of dict
        List of dictionaries containing simulation data for each trial as returned by
        either the ``parallel`` call in ``JoblibBackend`` or by ``run_subprocess`` in
        ``MPIBackend``.
    net : Network object
        The Network object that was simulated.
    n_trials : int
        Number of trials simulated.
    postproc : bool
         Deprecated. If True, smoothing (``dipole_smooth_win``) and scaling
        (``dipole_scalefctr``) values are read from the ``Network``'s parameter file,
        and applied to the dipole objects before returning (the default ``Network``
        parameter file, `hnn_core/param/default.json`, uses a smoothing value of 30 ms
        and a scaling factor of 3000). Note that this setting only affects the dipole
        waveforms, and not somatic voltages, possible extracellular recordings etc. The
        preferred way is to use the :meth:`~hnn_core.dipole.Dipole.smooth` and
        :meth:`~hnn_core.dipole.Dipole.scale` methods after the simulation is run instead. In all preceding
        codepaths, this defaults to False.
    baseline_correction : bool
        Whether to apply the baseline correction after simulation (which correction is
        used depends on ``Network._model_variant``).

    Returns
    -------
    dpls : list of Dipole
        Returns a list of Dipoles, one for each trial, and saves spiking info in ``net``
    """
    dpls = list()

    # create CellResponse object with metadata
    cell_type_metadata = {
        name: entry["cell_metadata"] for name, entry in net.cell_types.items()
    }
    cell_type_names = list(net.cell_types.keys())
    cell_response = CellResponse(
        cell_type_names=cell_type_names,
        cell_type_metadata=cell_type_metadata,
        times=sim_data[0]["times"],
    )
    net.cell_response = cell_response

    for idx in range(n_trials):
        # cell response

        spike_times_sorted = []
        spike_gids_sorted = []
        pairs = sorted(zip(sim_data[idx]["spike_times"], sim_data[idx]["spike_gids"]))
        for spike_time, spike_gid in pairs:
            spike_times_sorted.append(spike_time)
            spike_gids_sorted.append(spike_gid)

        net.cell_response._spike_times.append(spike_times_sorted)
        net.cell_response._spike_gids.append(spike_gids_sorted)
        net.cell_response.update_types(net.gid_ranges)
        net.cell_response._vsec.append(sim_data[idx]["vsec"])
        net.cell_response._isec.append(sim_data[idx]["isec"])
        net.cell_response._ca.append(sim_data[idx]["ca"])

        # extracellular array
        for arr_name, arr in net.rec_arrays.items():
            # voltages is a n_trials x n_contacts x n_samples array
            arr._data.append(sim_data[idx]["rec_data"][arr_name])
            arr._times = sim_data[idx]["rec_times"][arr_name]

        # dipole
        dpl = Dipole(
            times=sim_data[idx]["times"],
            data=sim_data[idx]["dpl_data"],
            model_variant=net._model_variant,
        )

        # get number of pyramidal neurons
        N_pyr_x = net._N_pyr_x
        N_pyr_y = net._N_pyr_y
<<<<<<< HEAD
<<<<<<< HEAD
        if bsl_cor == "jones":
            if net._verbose:
                print("Applying Jones baseline correction", flush=True)
            dpl._baseline_renormalize(N_pyr_x, N_pyr_y)  # XXX cf. #270

        dpl._convert_fAm_to_nAm()  # always applied, cf. #264

=======
        if bsl_cor == "neymotin" or bsl_cor == "jones":
            if net._verbose:
                print("Applying Neymotin baseline correction", flush=True)
            dpl._baseline_renormalize(N_pyr_x, N_pyr_y)  # XXX cf. #270

            if bsl_cor == "jones":
                warnings.warn(
                    "bsl_cor='jones' deprecated as the model has been renamed to neymotin_2020_model."
                    "Please use bsl_cor='neymotin'.",
                    FutureWarning,
                )

        dpl._convert_fAm_to_nAm()  # always applied, cf. #264

        # The Duecker baseline correction was made after already converting from fAm to
        # nAm.
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
        if bsl_cor == "duecker":
            if net._verbose:
                print("Applying Duecker model baseline correction", flush=True)
            dpl._baseline_renormalize_dueckerET()

<<<<<<< HEAD
=======
        if bsl_cor == "none":
            print("No baseline correction applied.", flush=True)
=======
        if baseline_correction:
            dpl._correct_baseline(N_pyr_x, N_pyr_y)
            dpl._convert_fAm_to_nAm()  # always applied, cf. #264, convert after baseline correction
            dpl._baseline_correction_applied = True
            net._baseline_correction_applied = True
        else:
            warn("No baseline correction applied.")
            dpl._convert_fAm_to_nAm()
            # Only in case someone sets it to True, then runs a simulation, then sets it
            # to False, and then runs another simulation.
            dpl._baseline_correction_applied = False
            net._baseline_correction_applied = False
>>>>>>> a8447250 ([MRG] Remove bsl_cor argument and add baseline correction function to network object (#1343))

>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
        if postproc:
            window_len = net._params["dipole_smooth_win"]  # specified in ms
            fctr = net._params["dipole_scalefctr"]
            if window_len > 0:  # param files set this to zero for no smoothing
                dpl.smooth(window_len=window_len)
            if fctr > 0:
                dpl.scale(fctr)
        dpls.append(dpl)

    return dpls


def _get_mpi_env(autoload_mpi_library=True, mpi_lib_path=None):
    """Set some MPI environment variables.

    Parameters
    ----------
    autoload_mpi_library : bool, default=True
        Whether to automatically locate the MPI library file shipped by the PyPI
        'openmpi' package (if installed) and point NEURON to it via the
        'MPI_LIB_NRN_PATH' environment variable. If True (the default) and the MPI
        library is found, 'MPI_LIB_NRN_PATH' will be overwritten if it has already been
        set in your environment. Forced to False if 'mpi_lib_path' is provided.
    mpi_lib_path : None | str | Path, default=None
        Absolute path to a user-supplied MPI library file (NOT a directory) such as
        '/usr/lib/libmpi.so.40' on Linux or '/usr/lib/libmpi.40.dylib' on macOS that
        NEURON should load. This file path will be passed to NEURON via the
        'MPI_LIB_NRN_PATH' environment variable. If provided, 'autoload_mpi_library' is
        forced to False and 'MPI_LIB_NRN_PATH' will be overwritten if it has already
        been set in your environment. Note that we do not validate the whether the file
        is correct or will work with NEURON.
    """
    my_env = os.environ.copy()
    # For Linux systems
    if sys.platform != "win32":
        my_env["OMPI_MCA_btl_base_warn_component_unused"] = "0"

    if "darwin" in sys.platform:
        my_env["PMIX_MCA_gds"] = "^ds12"  # open-mpi/ompi/issues/7516
        my_env["TMPDIR"] = "/tmp"  # open-mpi/ompi/issues/2956

    # AES 2026-10-09: the below explains how and why we set our environment variables
    # the way we do below, in order to be able to use the "openmpi" PyPI package. Claude
    # Opus 5.5 was the one who figured this out.
    #
    # The "openmpi" PyPI package ships (among many other things), two files that both
    # correspond to the important library file that NEURON needs in order to use MPI:
    # libmpi.so.40 (linux) / libmpi.40.dylib (macos), and libmpi.so (linux) /
    # libmpi.dylib (macos). The former is the ACTUAL library file that we need, while
    # the latter is a linker script that points to the former.
    #
    # We face two problems:
    # 1. Firstly, Python wheels cannot ship true symlinks, and so the "openmpi"'s
    #   packaged libmpi.so / libmpi.dylib files are instead "linker scripts" that
    #   consist simply of text that redirect to the proper file.
    # 2. The second problem is that NEURON's MPI code uses C's "dlopen" to load the
    #   library, and dlopen does not understand linker scripts.
    #
    # In other words, NEURON cannot read the linker script from the "openmpi" PyPI
    # package, and so therefore setting our usual "LD_LIBRARY_PATH" /
    # "DYLD_LIBRARY_PATH" environment variables do NOT work for this particular MPI
    # install. (This is not an issue if we install openmpi from Conda, since Conda can
    # ship true symlinks, meaning in that case we can simply use "LD_LIBRARY_PATH" /
    # "DYLD_LIBRARY_PATH". However, the whole point of this is to get away from Conda.)
    #
    # We get around the problem in two ways:
    # 1. We use NEURON's "MPI_LIB_NRN_PATH" environment variable, which points NEURON to
    #   the *exact* library file.
    # 2. We use a regular expression (written by Claude, of course) that matches the
    #   library file (either libmpi.so.<number> or libmpi.<number>.dylib), then set the
    #   "MPI_LIB_NRN_PATH" environment variable to that file.
    #
    # I've manually inspected all the linux x86_64 and macox arm64 wheels in
    # https://pypi.org/project/openmpi/#history and verified that the filenames are
    # always the same for their respective OS's, so the regex should always work. It
    # is extremely unlikely that the filenames will change in the future.
    if mpi_lib_path is not None:
        my_env["MPI_LIB_NRN_PATH"] = str(mpi_lib_path)
    elif autoload_mpi_library:
        mpi_lib = _get_pip_openmpi_lib()
        if mpi_lib is not None:
            my_env["MPI_LIB_NRN_PATH"] = mpi_lib

    return my_env


def _get_pip_openmpi_lib():
    """Return the path of libmpi from the PyPI 'openmpi' package, if any."""
    try:
        files = distribution("openmpi").files
        if files is None:
            raise RuntimeError(
                "No files found in the PyPI 'openmpi' distribution, "
                "please re-install the package"
            )
    except PackageNotFoundError:
        print(
            "PyPI 'openmpi' package not found; attempting to use system MPI if "
            "available."
        )
        return None
    for f in files:
        # Should match libmpi.so.40 (linux) / libmpi.40.dylib (macos)
        if re.fullmatch(r"libmpi(\.\d+\.dylib|\.so\.\d+)", f.name):
            # Not using Path here since environment variables have to use strings, and
            # we do NOT want to follow symlinks in this unique case:
            return os.path.abspath(f.locate())
    return None


def run_subprocess(
    command, obj, timeout, proc_queue=None, verbose=False, *args, **kwargs
):
    """Run process and communicate with it.
    Parameters
    ----------
    command : list of str | str
        Command to run as subprocess (see subprocess.Popen documentation).
    obj : object
        The object to write to stdin after starting child process
        with MPI command.
    timeout : float
        The number of seconds to wait for a process without output.
    verbose : bool, default False
        If True, prints progress messages and status updates to stdout.
    *args, **kwargs : arguments
        Additional arguments to pass to subprocess.Popen.
    Returns
    -------
    child_data : object
        The data returned by the child process.
    """

    # each loop while waiting will involve two Queue.get() timeouts, each
    # 0.01s. This calculation will error on the side of a longer timeout
    # than is specified because more is done each loop that just Queue.get()
    timeout_cycles = timeout / 0.02

    ## Maybe leaving this print for debugging purposes
    raw_pickle = pickle.dumps(obj)
    pickled_obj = base64.b64encode(raw_pickle)
    if verbose:
        print(
            f"Network size': {len(raw_pickle)} bytes ({len(raw_pickle) / 1024:.2f} KB)",
            flush=True,
        )

    # non-blocking adapted from https://stackoverflow.com/questions/375427/non-blocking-read-on-a-subprocess-pipe-in-python#4896288  # noqa: E501
    out_q = Queue()
    err_q = Queue()

    threads_started = False

    try:
        ## Timing subproces
        t_start = time.time()
        proc = Popen(command, stdin=PIPE, stdout=PIPE, stderr=PIPE, *args, **kwargs)

        # now that the process has started, add it to the queue
        # used by MPIBackend.terminate()
        if proc_queue is not None:
            proc_queue.put(proc)

        # set up polling first so all of child's stdout/stderr
        # gets captured
        event = Event()
        out_t = Thread(target=_thread_handler, args=(event, proc.stdout, out_q))
        err_t = Thread(target=_thread_handler, args=(event, proc.stderr, err_q))
        out_t.start()
        err_t.start()
        threads_started = True
        data_received = False
        sent_network = False
        count_since_last_output = 0
        ## Keep track of the process is still running
        stay_alive_interval = 60.0
        last_alive_t = time.time()

        ## Wait for NEURON starts and sends first response
        first_output_received = False
        t_start = time.time()

        ## loop while the process is running the simulation
        # This loop coordinates the parent-child communication protocol:
        #
        # 1. Send the network: on the first iteration, serializes and writes the
        #    network object to the child's stdin via _write_net(). The child's
        #    rank 0 reads it, deserializes it, and broadcasts it to all MPI ranks.
        #
        # 2. Wait for results: after sending, polls the child's stdout
        #    (_echo_child_output) for NEURON progress output and stderr
        #    (_get_data_from_child_err) for the "@data_file:PATH:SIZE@" signal.
        #    The child writes simulation results to a temp file and sends only
        #    the file path + byte count over stderr to avoid pipe buffer deadlocks
        #    with large payloads.
        #
        # 3. Acknowledge and exit: once the file signal is received, sends
        #    "@data_received@" to the child's stdin so the child can exit cleanly,
        #    then waits for the subprocess to terminate.
        #
        # TODO: This polling loop needs more love. It needs to be addressed in a future PR.
        #   A cleaner design would use an event-driven approach (e.g. asyncio or a
        #   proper event queue) with more robust timeout handling. The current
        #   implementation is intentionally left as a skeleton so the next
        #   implementation can use it as a reference for the communication protocol
        #   and exit conditions.

        while True:
            child_terminated = proc.poll() is not None

            # While polling for if data has been received, add the startup message if
            # this is the first time the loop is being run. Then, check for whether data
            # has been received anew.
            #
            # This also includes our error detection.
            if not data_received:
                child_out = _echo_child_output(out_q)
                if child_out:
                    if not first_output_received:
                        if verbose:
                            print(
                                f"nrniv startup time: {time.time() - t_start:.2f}s | "
                                f"first output: {repr(child_out[:200])}",
                                flush=True,
                            )
                        first_output_received = True

                    count_since_last_output = 0
                else:
                    count_since_last_output += 1

                # look for data length and file location in stderr and print child stdout
                data_len, proc_data_path_file = _get_data_info_from_child_err(err_q)
                if data_len > 0:
                    data_received = True
                    _write_child_exit_signal(proc.stdin)
                elif child_terminated:
                    # child terminated early, and we already
                    # captured output left in queues
                    warn("Child process failed unexpectedly")
                    kill_proc_name("nrniv")
                    break

            # This is expected to only run once: on the first while iteration, we will
            # send the pickled Network, which is necessary to START the simulation.
            if not sent_network:
                # Send network object to child so it can start
                try:
                    _write_net(proc.stdin, pickled_obj)
                except BrokenPipeError:
                    # child failed during _write_net(). get the
                    # output and break out of loop on the next
                    # iteration
                    warn(
                        "Received BrokenPipeError exception. "
                        "Child process failed unexpectedly"
                    )
                    continue
                else:
                    sent_network = True
                    # This is not the same as "network received", but we
                    # assume it was successful and move on to waiting for
                    # data in the next loop iteration.

            # This tracks how long the simulation has been running without output.
            # Currently, any forced timeout errors are disabled.
            if not child_terminated and count_since_last_output > timeout_cycles:
                if sent_network:
                    # nrniv child is computing silently ,dont timeout
                    # Print feedback to user the process is still running
                    t_now = time.time()
                    if t_now - last_alive_t >= stay_alive_interval:
                        elapsed_time = t_now - t_start
                        print(
                            "MPI simulation is still running. This may take several minutes."
                            f"({elapsed_time:.1f}s elapsed)"
                            "You may cancel if there is no response for a long time.",
                            flush=True,
                        )
                        last_alive_t = t_now
                    count_since_last_output = 0
                else:
                    warn(
                        "Timeout exceeded while waiting for child process output"
                        ". Terminating..."
                    )
                    kill_proc_name("nrniv")
                    break

            # This is the successful exit condition.
            if child_terminated and data_received:
                # both exit conditions have been met (also we know that
                # the network has been sent)
                if verbose:
                    print(f"process terminated after {time.time() - t_start:.2f}s")
                break

    except KeyboardInterrupt:
        warn("Received KeyboardInterrupt. Stopping simulation process...")

    if threads_started:
        # stop the threads
        event.set()  # close signal
        out_t.join()
        err_t.join()

    # wait for the process to terminate. we need use proc.communicate to
    # read any output at its end of life.
    try:
        outs, errs = proc.communicate(timeout=2)
    except TimeoutExpired:
        proc.kill()
        # wait for output again after kill signal
        outs, errs = proc.communicate(timeout=2)

    sys.stdout.write(outs)
    sys.stdout.write(errs)

    if proc.returncode is None:
        # It's theoretically possible that we have received data
        # and exited the loop above, but the child process has not
        # yet terminated. This is unexpected unless KeyboarInterrupt
        # is caught
        proc.terminate()
        try:
            proc.wait(1)  # wait maximum of 1s
        except TimeoutExpired:
            warn("Could not kill python subprocess: PID %d" % proc.pid)

    if not proc.returncode == 0:
        # simulation failed with a numeric return code
        raise RuntimeError("MPI simulation failed. Return code: %d" % proc.returncode)

    child_data = _process_child_data(proc_data_path_file, data_len)

    # clean up the queue
    try:
        proc_queue.get_nowait()
    except Empty:
        pass

    return proc, child_data


def _process_child_data(path_data_file, data_len):
    """Process the data returned by child process.

    Parameters
    ----------
    path_data_file
        Path to the temporary file written by the child.
    data_len
        Expected byte count for integrity check.

    Returns
    -------
    data_unpickled : object
        The unpickled data.
    """
    if path_data_file is None or data_len == 0:
        # This is indicative of a failure. For debugging purposes.
        raise RuntimeError("MPI simulation didn't produce a result file. ")

    try:
        with open(path_data_file, "rb") as f:
            data_bytes = f.read()
    except FileNotFoundError:
        warn("Result file not found in path %s" % path_data_file)
        warn("data length expected %d" % data_len)
        raise RuntimeError("MPI result file missing: %s" % path_data_file)
    except PermissionError:
        warn("Permission denied reading result file: %s" % path_data_file)
        warn("data length expected %d" % data_len)
        raise RuntimeError("MPI result file unreadable: %s" % path_data_file)
    finally:
        try:
            os.unlink(path_data_file)
        except OSError:
            pass

    if len(data_bytes) != data_len:
        warn(
            "Length of received data unexpected. Expecting %d bytes, "
            "got %d" % (data_len, len(data_bytes))
        )
    return pickle.loads(data_bytes)


# This is the input side.
# sending the network configuration to NEURON
def _echo_child_output(out_q):
    out = ""
    while True:
        try:
            out += out_q.get(timeout=0.01)
        except Empty:
            break

    # Return the output instead of just a boolean value so callers can
    # tell if anything was received and check the actual content
    # (logging the first line of nrniv output).
    if len(out) > 0:
        sys.stdout.write(out)
        return out
    return ""


def _get_data_info_from_child_err(err_q):
    err = ""
    data_length = 0
    data_file = None

    while True:
        try:
            err += err_q.get(timeout=0.01)
        except Empty:
            break

    # check for file signal @data_file
    # This regex is trying to find the string
    # @data_file:(path_to_file):(size_of_data)
    # where path is a path to a file system and size_of_data is a number
    file_match = re.search(r"@data_file:(.+):(\d+)@", err)
    if file_match is not None:
        data_file = file_match.group(1)
        data_length = int(file_match.group(2))
        err = err[: file_match.start()] + err[file_match.end() :]

    # print the rest of the child's stderr to our stdout
    sys.stdout.write(err)

    return data_length, data_file


def _has_mpi4py():
    """Determine if mpi4py is present."""
    try:
        import mpi4py  # noqa
    except ImportError:
        return False
    else:
        return True


def _has_psutil():
    """Determine if psutil is present."""
    try:
        import psutil  # noqa
    except ImportError:
        return False
    else:
        return True


def requires_mpi4py(function):
    """Decorator for testing functions that require MPI."""
    import pytest

    try:
        import mpi4py

        assert hasattr(mpi4py, "__version__")
        skip = False
    except (ImportError, ModuleNotFoundError) as err:
        if "TRAVIS_OS_NAME" not in os.environ:
            skip = True
        else:
            raise ImportError(err)
    reason = "mpi4py not available"
    return pytest.mark.skipif(skip, reason=reason)(function)


def requires_psutil(function):
    """Decorator for testing functions that require psutil."""
    import pytest

    try:
        import psutil

        assert hasattr(psutil, "__version__")
        skip = False
    except (ImportError, ModuleNotFoundError) as err:
        if "TRAVIS_OS_NAME" not in os.environ:
            skip = True
        else:
            raise ImportError(err)
    reason = "psutil not available"
    return pytest.mark.skipif(skip, reason=reason)(function)


def requires_openmpi_package(function):
    """Decorator for testing functions that require the PyPI 'openmpi' package."""
    import pytest

    try:
        distribution("openmpi")
        skip = False
    except PackageNotFoundError:
        skip = True
    reason = "PyPI 'openmpi' package not available"
    return pytest.mark.skipif(skip, reason=reason)(function)


def _extract_data_length(data_str, object_name):
    data_len_match = re.search("@end_of_%s:" % object_name + r"(\d+)@", data_str)
    if data_len_match is not None:
        return int(data_len_match.group(1))
    else:
        raise ValueError("Couldn't find data length in string")


def _extract_data(data_str, object_name):
    start_idx = 0
    end_idx = 0
    start_match = re.search("@start_of_%s@" % object_name, data_str)
    if start_match is not None:
        start_idx = start_match.end()
    else:
        # need start signal
        return ""

    end_match = re.search("@end_of_%s:" % object_name + r"\d+@", data_str)
    if end_match is not None:
        end_idx = end_match.start()

    return data_str[start_idx:end_idx]


# Next 3 functions are from HNN. Will move here. They require psutil
def _kill_procs(procs):
    """Tries to terminate processes in a list before sending kill signal"""
    from psutil import wait_procs, NoSuchProcess

    # try terminate first
    for p in procs:
        try:
            p.terminate()
        except NoSuchProcess:
            pass
    _, alive = wait_procs(procs, timeout=6)

    # now try kill
    for p in alive:
        p.kill()
    _, alive = wait_procs(procs, timeout=6)

    return alive


def _get_procs_running(proc_name):
    """Return a list of processes currently running"""
    from psutil import process_iter

    process_list = []
    for p in process_iter(attrs=["name", "exe", "cmdline"]):
        if (
            proc_name == p.info["name"]
            or (p.info["exe"] is not None and Path(p.info["exe"]).name == proc_name)
            or (p.info["cmdline"] and p.info["cmdline"][0] == proc_name)
        ):
            process_list.append(p)
    return process_list


def kill_proc_name(proc_name):
    """Make best effort to kill processes

    Parameters
    ----------
    proc_name : str
        A string to match process names against and kill all matches

    Returns
    -------
    killed_procs : bool
        True if any processes were killed
    """

    killed_procs = False
    procs = _get_procs_running(proc_name)
    if len(procs) > 0:
        running = _kill_procs(procs)
        if len(running) > 0:
            if len(running) < len(procs):
                killed_procs = True
            pids = [str(proc.pid) for proc in running]
            warn("Failed to kill nrniv process(es) %s" % ",".join(pids))
        else:
            killed_procs = True

    return killed_procs


def _write_net(stream, pickled_net):
    stream.flush()
    stream.write("@start_of_net@")
    stream.write(pickled_net.decode())
    stream.write("@end_of_net:%d@\n" % len(pickled_net))
    stream.flush()


def _write_child_exit_signal(stream):
    stream.flush()
    stream.write("@data_received@\n")
    stream.flush()


class JoblibBackend(object):
    """The JoblibBackend class.

    Parameters
    ----------
    n_jobs : int | None
        The number of jobs to start in parallel. If None, then 1 trial will be
        started without parallelism

    Attributes
    ----------
    n_jobs : int
        The number of jobs to start in parallel
    """

    def __init__(self, n_jobs=1):
        self.n_jobs = n_jobs

    def _parallel_func(self, func):
        if self.n_jobs != 1:
            try:
                from joblib import Parallel, delayed
            except ImportError:
                warn("joblib not installed. Cannot run in parallel.")
                self.n_jobs = 1
        if self.n_jobs == 1:
            my_func = func
            parallel = list
        else:
            parallel = Parallel(self.n_jobs)
            my_func = delayed(func)

        return parallel, my_func

    def __enter__(self):
        global _BACKEND

        self._old_backend = _BACKEND
        _BACKEND = self

        return self

    def __exit__(self, type, value, traceback):
        global _BACKEND

        _BACKEND = self._old_backend

    def simulate(
        self, net, tstop, dt, n_trials, postproc=False, baseline_correction=True
    ):
        """Simulate the HNN model

        Parameters
        ----------
        net : Network object
            The Network object specifying how cells are connected.
        tstop : float
            The simulation stop time (ms).
        dt : float
            The integration time step of h.CVode (ms)
<<<<<<< HEAD
        postproc : bool
            If False, no postprocessing applied to the dipole
<<<<<<< HEAD
        bsl_cor : str
            The baseline correction method to use. Options are 'calcium' and
            'jones'.
=======
        bsl_cor : {"jones", "duecker"}, default="jones"
            Baseline correction method. For neymotin_2020_model and law_2021_model, use
            method 'jones' (manual correction). For duecker_ET_model, use method
            'duecker'.
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
=======
        n_trials : int
            Number of trials to simulate.
        postproc : bool, default=False
            Deprecated. If True, smoothing (``dipole_smooth_win``) and scaling
            (``dipole_scalefctr``) values are read from the ``Network``'s parameter
            file, and applied to the dipole objects before returning (the default
            ``Network`` parameter file, `hnn_core/param/default.json`, uses a smoothing
            value of 30 ms and a scaling factor of 3000). Note that this setting only
            affects the dipole waveforms, and not somatic voltages, possible
            extracellular recordings etc. The preferred way is to use the
            :meth:`~hnn_core.dipole.Dipole.smooth` and
            :meth:`~hnn_core.dipole.Dipole.scale` methods after the simulation is run instead.
        baseline_correction : bool, default=True
            Whether to apply the baseline correction after simulation (which correction
            is used depends on ``Network._model_variant``). Defaults to True, applying
            the appropriate correction.
>>>>>>> a8447250 ([MRG] Remove bsl_cor argument and add baseline correction function to network object (#1343))

        Returns
        -------
        dpl: list of Dipole
            The Dipole results from each simulation trial
        """
        if net._verbose:
            print(
                f"Joblib will run {n_trials} trial(s) in parallel by "
                f"distributing trials over {self.n_jobs} jobs."
            )
        parallel, myfunc = self._parallel_func(_simulate_single_trial)
        sim_data = parallel(
            myfunc(net, tstop, dt, trial_idx) for trial_idx in range(n_trials)
        )

        dpls = _gather_trial_data(
            sim_data,
            net=net,
            n_trials=n_trials,
            postproc=postproc,
            baseline_correction=baseline_correction,
        )

        return dpls


def _determine_cores_hwthreading(
    use_hwthreading_if_found: bool = True,
    sensible_default_cores: bool = True,
) -> tuple[int, bool]:
    """Return the available core number and if hardware-threading is detected.

    If the first argument 'use_hwthreading_if_found' is 'True', then the
    function will attempt to detect if hardware-threading is present via
    comparing the logical vs physical number of cores. In this case, one of the
    two following outcomes happens:

    Outcome 1. If hardware-threading is detected, the returned 'core_count'
        will return the number of available cores assuming that each physical
        core provides 2 threaded 'logical' cores. The returned
        'hwthreading_present' will return 'True'.
    Outcome 2. If hardware-threading is not detected, the returned 'core_count'
        will return the number of available cores, and each available physical
        core will only be counted once. The returned 'hwthreading_present' will
        return 'False'.

    If the first argument 'use_hwthreading_if_found' is 'False', then the
    function always returns the same behavior as Outcome 2 above, regardless of
    whether hardware-threading is detected or not.

    This is important for systems where the number of available cores is
    partitioned such as on HPC systems, but is also important for determining
    hardware support for hardware-threading. Hardware-threading ("hwthread" in
    OpenMPI parlance), simultaneous multi-threading (SMT,
    https://en.wikipedia.org/wiki/Simultaneous_multithreading ), and [Intel]
    Hyperthreading are all terms used interchangeably, and are essentially
    equivalent.

    Parameters
    ----------
    use_hwthreading_if_found : bool
        Whether to detect support for hardware-threading. Defaults to
        'True'. See above for description of behavior.
    sensible_default_cores : bool
        Whether to decrease the number of cores returned in a "reasonable
        manner", such that it balances speed with the user
        experience. Specifically, this means that if the number of available
        cores is greater than some threshold (default 12), the threshold number
        of cores will be used instead of the total. If the number of cores is
        greater than 2 but less than the threshold (default 12), then the
        number of cores used will be subtracted by 1, so that there is a core
        left unused for the sake of the OS. Defaults to 'True'.

    Returns
    -------
    core_count : int
        Number of CPU cores available for use by a process.
    hwthreading_present : bool
        Whether or not hardware-threading is present on some or all of the
        logical CPU cores.
    """
    # Needs its own import checks since it may be called by the GUI before
    # MPIBackend()
    if _has_mpi4py() and _has_psutil():
        import platform
        import psutil

        if platform.system() == "Darwin":
            # In Macos' case here, the situation is relatively simple, and we
            # can determine all the information we need. We are never using
            # Macos in an HPC environment, so even though we cannot use
            # `psutil.Process().cpu_affinity()` in Macos, we do not need it.

            # First, let's get both the "logical" and "physical" cores of the
            # system: 1. In the case of older Macs with Intel CPUs, this will
            # detect each *single* Intel-Hyperthreaded physical-CPU as *two*
            # distinct logical-CPUs. Similarly, the number of physical-CPUs
            # detected will be less than the number of logical-CPUs (though not
            # necessarily half!).  2. In the case of newer Macs with Apple
            # Silicon CPUs, the logical-CPUs will be equal to the
            # physical-CPUs, since these CPUs do not tell the system that they
            # have hardware-threading.
            logical_core_count = psutil.cpu_count(logical=True)
            physical_core_count = psutil.cpu_count(logical=False)

            # We can compare these numbers to automatically determine which CPU
            # architecture is present, and therefore if hardware-threading is
            # present too:
            hwthreading_detected = logical_core_count != physical_core_count

            # By default, return logical core number and, if present,
            # hardware-threading. If the user informs us that they don't want
            # hardware-threading, return physical core number and no
            # hwthreading_present flag.
            if use_hwthreading_if_found:
                core_count = logical_core_count
                hwthreading_present = hwthreading_detected
            else:
                core_count = physical_core_count
                hwthreading_present = False

        elif platform.system() == "Linux":
            # In Linux's case here, the situation is more complex:
            #
            # 1. In the case of non-HPC Linux computers with Intel chips, the
            #    situation will be similar to the above Macos Intel-CPU case:
            #    if there are Intel-Hyperthreaded cores, then the number of
            #    logical cores will be greater than the number of physical
            #    cores (but not necessarily double!). Additionally, in this
            #    case, the number of "affinity" cores (which are the cores
            #    actually able to be used by new Processes) will be equal to
            #    the number of logical cores. Pretty simple.
            #
            # 2. In the case of non-HPC Linux computers with AMD chips, I do
            #    not know what will happen. I suspect that, for AMD chips with
            #    their "SMT" feature ("Simultaneous Multi-Threading",
            #    equivalent to Intel's trademarked Hyperthreading), they will
            #    probably behave identically to the Intel Linux case, and
            #    should work the same.
            #
            # 3. In the case of HPC Linux computers such as allocations on
            #    OSCAR, however, it's different:
            #
            #    A. Hardware-Threading: The number of logical and physical
            #    cores reported are always equal to each other. It is not clear
            #    to me if you can enable true hardware-threading on OSCAR, nor
            #    if you can even detect it. The closest that OSCAR has to
            #    documentation about requesting multiple threads is here:
            #    https://docs.ccv.brown.edu/oscar/submitting-jobs/
            #    mpi-jobs#hybrid-mpiopenmp
            #    which discusses using `--cpus-per-task` and then setting a
            #    custom OpenMP environment variable. (Note that OpenMP is a
            #    very, very different technology than OpenMPI!) Similarly, I
            #    cannot get a successful allocation using the option
            #    `--threads-per-core` (see
            #    https://slurm.schedmd.com/sbatch.html ) when using any value
            #    except one. Fortunately, since the logical CPU number appears
            #    to always match the physical number, OSCAR should always fail
            #    our hardware-threading detection "test".
            #
            #    B. Cores: Depending on your OSCAR allocation, the number of
            #    cores you are allowed to use will change, but it appears it
            #    will always be reflected by the affinity CPU count. In
            #    contrast, the logical or physical CPU counts are those of the
            #    node as a whole, which you do NOT necessarily have access to,
            #    depending on your allocation. For a single node, the number of
            #    physical and logical cores appears to always be equal. The
            #    affinity core number will always be less than or equal to the
            #    number of physical (or logical) cores.
            logical_core_count = psutil.cpu_count(logical=True)
            physical_core_count = psutil.cpu_count(logical=False)
            affinity_core_count = len(psutil.Process().cpu_affinity())

            hwthreading_detected = logical_core_count != physical_core_count

            if use_hwthreading_if_found:
                # If we want to use hardware-threading if it's detected, then
                # in all three of the above cases, we can simply use the CPU
                # affinity count for our number of cores, and pass the result
                # of our hardware-threading detection check.
                core_count = affinity_core_count
                hwthreading_present = hwthreading_detected
            else:
                # If the user informs us they don't want hardware-threading,
                # then:
                # 1. In the Linux-laptop case, affinity core number is the same
                #    as logical core number (i.e. including hardware-threaded
                #    cores). We should use the physical core number, which will
                #    always be less than or equal to the affinity core number.
                # 2. In the OSCAR/HPC case, physical core number is the same as
                #    logical core number. We should use the affinity core
                #    number, which, in a single node, will always be less than
                #    or equal to the physical core number.
                core_count = min(physical_core_count, affinity_core_count)
                hwthreading_present = False

        else:
            # In Windows' and all other cases here, "all bets are off". We do
            # not currently officially support MPIBackend() usage on Windows
            # due to the difficulty of its install, and there are outstanding
            # issues with trying to use hardware-threads in particular: see
            # https://github.com/jonescompneurolab/hnn-core/issues/589 .
            #
            # Therefore, we also do not support hardware-threading in this
            # case, and it is disabled by default here. The cores reported are
            # the non-hardware-threaded physical cores.
            physical_core_count = psutil.cpu_count(logical=False)
            core_count = physical_core_count
            hwthreading_present = False

        default_threshold = 12
        if sensible_default_cores:
            if core_count > default_threshold:
                core_count = default_threshold
            elif core_count > 2:
                # This way, sensible defaults still always returns multiple
                # cores if multiple are available.
                core_count = core_count - 1
    else:
        missing_packages = list()
        if not _has_mpi4py():
            missing_packages += ["mpi4py"]
        if not _has_psutil():
            missing_packages += ["psutil"]
        missing_packages = " and ".join(missing_packages)
        warn(
            f"{missing_packages} not installed. Will run on single "
            "processor, with no hardware-threading."
        )
        core_count = 1
        hwthreading_present = False

    return [core_count, hwthreading_present]


class MPIBackend(object):
    """The MPIBackend class.

    Parameters
    ----------
    n_procs : None | int
        The number of MPI processes requested by the user. Defaults to 'None',
        in which case it will attempt to detect the number of cores (including
        hardware-threads) and start parallel simulation over all of them.
    mpi_cmd : str
        The name of the mpi launcher executable. Will use 'mpiexec' (openmpi)
        by default.
    use_hwthreading_if_found : bool
        Specifies whether the class should try to detect hardware-threading,
        and, if it is found, then both use MPI's '--use-hwthread-cpus' option
        and change the number of CPU cores used. Defaults to 'True'. Note that
        this is passed to an option of the same name in
        `_determine_cores_hwthreading`; see that function for more details.
    sensible_default_cores : bool
        Whether to decrease the number of cores returned in a "reasonable
        manner", such that it balances speed with the user
        experience. Specifically, this means that if the number of available
        cores is greater than some threshold (default 12), the threshold number
        of cores will be used instead of the total. If the number of cores is
        greater than 2 but less than the threshold (default 12), then the
        number of cores used will be subtracted by 1, so that there is a core
        left unused for the sake of the OS. Defaults to 'True'. Note that this
        is passed to an option of the same name in
        `_determine_cores_hwthreading`
    override_hwthreading_option : None | bool
        Force use of MPI's '--use-hwthread-cpus' support if changed from its
        default value of 'None'. By default, '--use-hwthread-cpus' is only
        passed if the above argument 'use_hwthreading_if_found' is 'True' and
        if hardware-threading is detected. If this argument is set to 'True',
        then '--use-hwthread-cpus' will always be used, regardless of
        hardware-threading detection. If 'False', then '--use-hwthread-cpus'
        will never be used.
    override_oversubscribe_option : None | bool
        Force use of MPI's '--oversubscribe' support if changed from its
        default value of 'None'. By default, '--oversubscribe' is only passed
        if the user specifies a custom number of cores via 'n_procs' and if
        that number exceeds the number of detected available cores. If this
        argument is set to 'True', then '--oversubscribe' will always be
        used. If 'False', then '--oversubscribe' will never be used.
    verbose : bool, default False
        If True, prints progress messages and status updates to stdout.
    autoload_mpi_library : bool, default=True
        Whether to automatically locate the MPI library file shipped by the PyPI
        'openmpi' package (if installed) and point NEURON to it via the
        'MPI_LIB_NRN_PATH' environment variable. If True (the default) and the MPI
        library is found, 'MPI_LIB_NRN_PATH' will be overwritten if it has already been
        set in your environment. Forced to False if 'mpi_lib_path' is provided.
    mpi_lib_path : None | str | Path, default=None
        Absolute path to a user-supplied MPI library file (NOT a directory) such as
        '/usr/lib/libmpi.so.40' on Linux or '/usr/lib/libmpi.40.dylib' on macOS that
        NEURON should load. This file path will be passed to NEURON via the
        'MPI_LIB_NRN_PATH' environment variable. If provided, 'autoload_mpi_library' is
        forced to False and 'MPI_LIB_NRN_PATH' will be overwritten if it has already
        been set in your environment. Note that we do not validate the whether the file
        is correct or will work with NEURON.

    Attributes
    ----------
    n_procs : int
        The number of processes MPI will actually use (spread over cores). If 1
        is specified or mpi4py could not be loaded, the simulation will be run
        with the JoblibBackend
    mpi_cmd : list of str
        The mpi command with number of procs and options to be passed to Popen
    expected_data_length : int
        Used to check consistency between data that was sent and what
        MPIBackend received.
    proc_queue : threading.Queue
        A Queue object to hold process handles from Popen in a thread-safe way.
        There will be a valid process handle present the queue when a MPI
        simulation is running.
    verbose : bool, default False
        If True, prints progress messages and status updates to stdout.
    """

    def __init__(
        self,
        n_procs: Union[None, int] = None,
        mpi_cmd: str = "mpiexec",
        use_hwthreading_if_found: bool = True,
        sensible_default_cores: bool = True,
        override_hwthreading_option: Union[None, bool] = None,
        override_oversubscribe_option: Union[None, bool] = None,
        verbose: bool = False,
        autoload_mpi_library: bool = True,
        mpi_lib_path: Union[None, str, Path] = None,
    ) -> None:
        self.expected_data_length = 0
        if mpi_lib_path is not None:
            mpi_lib_path = os.path.abspath(mpi_lib_path)
            if not os.path.isfile(mpi_lib_path):
                raise FileNotFoundError(
                    f"MPI library file passed to 'mpi_lib_path' not found: "
                    f"{mpi_lib_path}"
                )
            autoload_mpi_library = False
        self.autoload_mpi_library = autoload_mpi_library
        self.mpi_lib_path = mpi_lib_path
        self.proc = None
        self.proc_queue = Queue()
        self.verbose = verbose

        # Check of psutil and mpi4py import has been moved into this function,
        # since this function is called by GUI before MPIBackend()
        # instantiated.
        n_available_cores, hwthreading_available = _determine_cores_hwthreading(
            use_hwthreading_if_found=use_hwthreading_if_found,
            sensible_default_cores=sensible_default_cores,
        )

        self.n_procs = n_available_cores if (n_procs is None) else n_procs

        # Begin constructing the main command.
        self.mpi_cmd = mpi_cmd

        # Use the hwthread option if the user wants to force it. Otherwise, use
        # hardware-threading if:
        # 1. the user has not changed 'override_hwthreading_option',
        # 2. if the user wants to use hardware-threading, and
        # 3. hardware-threading is detected.
        if (override_hwthreading_option is True) or (
            (override_hwthreading_option is None)
            and (use_hwthreading_if_found is True)
            and hwthreading_available
        ):
            self.mpi_cmd += " --use-hwthread-cpus"

        # Use the oversubscribe option if the user wants to force
        # it. Otherwise, if the user has not changed
        # 'override_oversubscribe_option', use our original heuristic: did user
        # specify the number of cores (see `n_procs` logic above), AND did they
        # specify more cores than are available?
        if (override_oversubscribe_option is True) or (
            (override_oversubscribe_option is None)
            and (self.n_procs > n_available_cores)
        ):
            warn(
                "Number of requested MPI processes exceeds available "
                "cores. Enabling MPI oversubscription automatically."
            )
            self.mpi_cmd += " --oversubscribe"
        elif (override_oversubscribe_option is False) and (
            self.n_procs > n_available_cores
        ):
            warn(
                "Number of requested MPI processes exceeds available "
                "cores. However, you have forced off MPI oversubscription. The"
                "MPI simulation will almost certainly fail. If you see this"
                "message, you should either decrease the number of 'n_procs'"
                "used or re-enable oversubscription, unless you know what you"
                "are doing and have made alternative changes. "
            )
            pass

        self.mpi_cmd += " -np " + str(self.n_procs)

        self.mpi_cmd += (
            " nrniv -python -mpi -nobanner "
            + sys.executable
            + " "
            + str(Path(sys.modules[__name__].__file__).parent / "mpi_child.py")
        )

        # Split the command into shell arguments for passing to Popen
        use_posix = True if sys.platform != "win32" else False
        self.mpi_cmd = shlex.split(self.mpi_cmd, posix=use_posix)

    def __enter__(self):
        global _BACKEND

        self._old_backend = _BACKEND
        _BACKEND = self

        return self

    def __exit__(self, type, value, traceback):
        global _BACKEND

        _BACKEND = self._old_backend

        # always kill nrniv processes for good measure
        if self.n_procs > 1:
            kill_proc_name("nrniv")

    def simulate(
        self, net, tstop, dt, n_trials, postproc=False, baseline_correction=True
    ):
        """Simulate the HNN model in parallel on all cores

        Parameters
        ----------
        net : Network object
            The Network object specifying how cells are
            connected.
        tstop : float
            The simulation stop time (ms).
        dt : float
            The integration time step of h.CVode (ms)
        n_trials : int
            Number of trials to simulate.
<<<<<<< HEAD
        postproc : bool
            If False, no postprocessing applied to the dipole
<<<<<<< HEAD
        bsl_cor : str
            The baseline correction method to use. Options are 'mean' and
            'jones'.
=======
        bsl_cor : {"jones", "duecker"}, default="jones"
            Baseline correction method. For neymotin_2020_model and law_2021_model, use
            method 'jones' (manual correction). For duecker_ET_model, use method
            'duecker'.
>>>>>>> 49f210fb ([MRG] Introduce Duecker ET model (revised history) (#1227))
=======
        postproc : bool, default=False
            Deprecated. If True, smoothing (``dipole_smooth_win``) and scaling
            (``dipole_scalefctr``) values are read from the ``Network``'s parameter
            file, and applied to the dipole objects before returning (the default
            ``Network`` parameter file, `hnn_core/param/default.json`, uses a smoothing
            value of 30 ms and a scaling factor of 3000). Note that this setting only
            affects the dipole waveforms, and not somatic voltages, possible
            extracellular recordings etc. The preferred way is to use the
            :meth:`~hnn_core.dipole.Dipole.smooth` and
            :meth:`~hnn_core.dipole.Dipole.scale` methods after the simulation is run instead.
        baseline_correction : bool, default=True
            Whether to apply the baseline correction after simulation (which correction
            is used depends on ``Network._model_variant``). Defaults to True, applying
            the appropriate correction.
>>>>>>> a8447250 ([MRG] Remove bsl_cor argument and add baseline correction function to network object (#1343))

        Returns
        -------
        dpl : list of Dipole
            The Dipole results from each simulation trial
        """

        # just use the joblib backend for a single core
        if self.n_procs == 1:
            print(
                "MPIBackend is set to use 1 core: transferring the "
                "simulation to JoblibBackend...."
            )
            return JoblibBackend(n_jobs=1).simulate(
                net,
                tstop=tstop,
                dt=dt,
                n_trials=n_trials,
                postproc=postproc,
                baseline_correction=baseline_correction,
            )

        if self.n_procs > net._n_cells:
            raise ValueError(
                f"More MPI processes were assigned than there "
                f"are cells in the network. Please decrease "
                f"the number of parallel processes (got n_procs="
                f"{self.n_procs}) over which you will "
                f"distribute the {net._n_cells} network neurons."
            )

        print(
            f"MPI will run {n_trials} trial(s) sequentially by "
            f"distributing network neurons over {self.n_procs} processes."
        )

        env = _get_mpi_env(
            autoload_mpi_library=self.autoload_mpi_library,
            mpi_lib_path=self.mpi_lib_path,
        )
        self.proc, sim_data = run_subprocess(
            command=self.mpi_cmd,
            obj=[net, tstop, dt, n_trials],
            timeout=10,
            proc_queue=self.proc_queue,
            verbose=self.verbose,
            env=env,
            cwd=os.getcwd(),
            universal_newlines=True,
        )

        dpls = _gather_trial_data(
            sim_data, net, n_trials, postproc, baseline_correction
        )
        return dpls

    def terminate(self):
        """Terminate running simulation on this MPIBackend

        Safe to call from another thread from the one `simulate_dipole`
        was called from.
        """
        proc = None
        try:
            proc = self.proc_queue.get(timeout=2)
        except Empty:
            warn("No currently running process to terminate")

        if proc is not None:
            proc.terminate()
            try:
                proc.wait(10)  # wait maximum of 10s
            except TimeoutExpired:
                warn("Could not kill python subprocess: PID %d" % proc.pid)
