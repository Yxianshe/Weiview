// Build with the Windows .NET Framework C# compiler:
// csc /nologo /target:winexe /r:System.Windows.Forms.dll /win32icon:weiview\icons\weiview-windows-dib.ico /out:"维观 Weiview.exe" tools\weiview_launcher.cs
using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class WeiviewLauncher
{
    [STAThread]
    private static int Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, ".venv", "Scripts", "pythonw.exe");
        try
        {
            if (!File.Exists(python))
                throw new FileNotFoundException("未找到项目 Python 环境：", python);
            Process.Start(new ProcessStartInfo(python, "-B -m weiview")
            {
                WorkingDirectory = root,
                UseShellExecute = false,
                CreateNoWindow = true
            });
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "维观 · 启动错误", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
