using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

// This launcher requires only Windows' .NET Framework, not a Python installation.
internal static class Launcher
{
    [STAThread]
    private static int Main(string[] args)
    {
        bool selfTest = args.Length == 1 && args[0] == "--self-test";
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string runtime = Path.Combine(root, "runtime");
        string log = "";
        try
        {
            if (args.Length != 0 && !selfTest)
                throw new ArgumentException("Supported option: --self-test");
            string logs = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OIIAStudio", "logs");
            Directory.CreateDirectory(logs);
            log = selfTest ? Path.Combine(root, "build-smoke.log") : Path.Combine(logs, "studio-" + DateTime.Now.ToString("yyyyMMdd-HHmmss-fff") + "-" + Process.GetCurrentProcess().Id + ".log");
            using (var writer = new StreamWriter(log, false, new UTF8Encoding(false)))
            {
                writer.AutoFlush = true;
                var start = new ProcessStartInfo(Path.Combine(runtime, "python.exe"), "-u -X utf8 -m oiia.portable_entry" + (selfTest ? " --self-test" : ""));
                start.WorkingDirectory = Path.Combine(root, "app");
                start.UseShellExecute = false;
                start.CreateNoWindow = true;
                start.RedirectStandardOutput = true;
                start.RedirectStandardError = true;
                start.StandardOutputEncoding = Encoding.UTF8;
                start.StandardErrorEncoding = Encoding.UTF8;
                foreach (string key in new[] { "PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE", "VIRTUAL_ENV", "TCL_LIBRARY", "TK_LIBRARY" })
                    start.EnvironmentVariables.Remove(key);
                start.EnvironmentVariables["PATH"] = Path.Combine(root, "bin") + ";" + runtime + ";" + Environment.SystemDirectory + ";" + Environment.GetFolderPath(Environment.SpecialFolder.Windows);
                start.EnvironmentVariables["OIIA_PORTABLE"] = "1";
                start.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
                string cache = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "OIIAStudio", "numba");
                Directory.CreateDirectory(cache);
                start.EnvironmentVariables["NUMBA_CACHE_DIR"] = cache;
                object guard = new object();
                using (var child = new Process())
                {
                    child.StartInfo = start;
                    DataReceivedEventHandler receive = delegate(object sender, DataReceivedEventArgs e) {
                        if (e.Data != null) lock (guard) writer.WriteLine(e.Data);
                    };
                    child.OutputDataReceived += receive;
                    child.ErrorDataReceived += receive;
                    child.Start();
                    child.BeginOutputReadLine();
                    child.BeginErrorReadLine();
                    child.WaitForExit();
                    if (child.ExitCode == 0) return 0;
                    throw new InvalidOperationException("OIIA Studio exited with code " + child.ExitCode);
                }
            }
        }
        catch (Exception ex)
        {
            if (log.Length != 0) try { File.AppendAllText(log, ex.ToString() + Environment.NewLine); } catch (IOException) { }
            if (!selfTest) MessageBox.Show(ex.Message + "\n\nLog: " + log, "OIIA Studio", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
