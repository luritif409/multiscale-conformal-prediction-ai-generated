$word=New-Object -ComObject Word.Application
try {
  $word.DisplayAlerts=0
  $word.AutomationSecurity=3
  foreach($name in 'Draft_Manuskrip_MCP','Manuskrip_MCP_Template_Jurnal') {
    $doc=$word.Documents.Open((Join-Path (Get-Location) "MCP_Studi/$name.docx"),$false,$true,$false)
    try {
      $doc.ExportAsFixedFormat((Join-Path (Get-Location) "MCP_Studi/smoke/$name.pdf"),17)
      $script:pages=$doc.ComputeStatistics(2)
      "$name $script:pages pages"
    } finally {
      $doc.Close(0)
    }
    & 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt\dependencies\native\poppler\Library\bin\pdftoppm.exe' -r 145 -png "MCP_Studi/smoke/$name.pdf" "MCP_Studi/smoke/$name"
    if ($LASTEXITCODE) {exit $LASTEXITCODE}
  }
} finally {
  $word.Quit(0)
}

