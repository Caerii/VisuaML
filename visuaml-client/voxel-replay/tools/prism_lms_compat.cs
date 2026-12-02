using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

// Adapt the memory flags in LM Studio's launch command to Prism's current CLI.
static class PrismLmsCompat
{
    static int Main(string[] arguments)
    {
        try
        {
            var command = Adapt(arguments);
            var engine = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "llama-server-prism.exe");
            using (var job = new ChildJob())
            using (var child = Process.Start(new ProcessStartInfo(engine, command) { UseShellExecute = false }))
            {
                job.Attach(child);
                child.WaitForExit();
                return child.ExitCode;
            }
        }
        catch (Exception exc)
        {
            Console.Error.WriteLine("Prism LM Studio adapter: " + exc.Message);
            return 1;
        }
    }

    static string Adapt(string[] arguments)
    {
        var args = new List<string>();
        bool? mmap = null;
        bool pin = false, direct = false, explicitMode = false;
        foreach (string arg in arguments)
        {
            switch (arg)
            {
                case "--mlock": pin = true; break;
                case "--no-mlock": pin = false; break;
                case "--direct-io": direct = true; break;
                case "--no-direct-io": direct = false; break;
                case "--mmap": mmap = true; break;
                case "--no-mmap": mmap = false; break;
                default:
                    explicitMode |= arg == "--load-mode" || arg == "-lm";
                    args.Add(arg);
                    break;
            }
        }

        if (!explicitMode && (mmap.HasValue || pin || direct))
        {
            args.Add("--load-mode");
            if (direct) args.Add("dio");
            else if (pin) args.Add(mmap == false ? "mlock" : "mmap+mlock");
            else args.Add(mmap == false ? "none" : "mmap");
        }

        return string.Join(" ", args.ConvertAll(Quote).ToArray());
    }

    static string Quote(string arg)
    {
        var result = new StringBuilder("\"");
        int slashes = 0;
        foreach (char c in arg)
        {
            if (c == '\\')
            {
                slashes++;
                continue;
            }
            result.Append('\\', c == '"' ? 2 * slashes + 1 : slashes);
            result.Append(c);
            slashes = 0;
        }
        return result.Append('\\', 2 * slashes).Append('"').ToString();
    }

    // Keep the engine lifetime tied to the launcher if LM Studio unloads forcibly.
    sealed class ChildJob : IDisposable
    {
        readonly IntPtr handle;

        public ChildJob()
        {
            handle = CreateJobObject(IntPtr.Zero, null);
            if (handle == IntPtr.Zero) throw new System.ComponentModel.Win32Exception();
            var info = new ExtendedLimits();
            info.Basic.LimitFlags = 0x2000;
            if (!SetInformationJobObject(handle, 9, ref info, (uint)Marshal.SizeOf(info)))
            {
                var error = new System.ComponentModel.Win32Exception();
                Dispose();
                throw error;
            }
        }

        public void Attach(Process child)
        {
            if (!AssignProcessToJobObject(handle, child.Handle))
            {
                var error = new System.ComponentModel.Win32Exception();
                if (child.HasExited) return;
                child.Kill();
                throw error;
            }
        }

        public void Dispose() { CloseHandle(handle); }

        [StructLayout(LayoutKind.Sequential)]
        struct BasicLimits
        {
            public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass, SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct ExtendedLimits
        {
            public BasicLimits Basic;
            public ulong ReadOperations, WriteOperations, OtherOperations;
            public ulong ReadBytes, WriteBytes, OtherBytes;
            public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
        }

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        static extern IntPtr CreateJobObject(IntPtr attributes, string name);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool SetInformationJobObject(IntPtr job, int code, ref ExtendedLimits info, uint length);
        [DllImport("kernel32.dll", SetLastError = true)]
        static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
        [DllImport("kernel32.dll")]
        static extern bool CloseHandle(IntPtr handle);
    }
}
