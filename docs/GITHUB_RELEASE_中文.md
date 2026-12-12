# GitHub代码候选包说明

本次只整理文件，没有创建仓库、上传或发布。`GITHUB_CODE_ONLY_20261025.zip`为公开准备候选，排除了`reference/`、运行输出、本机配置、原始数据和拟合模型。

推荐流程：

1. 先把教师包交老师审阅，按反馈修改并重新核验受影响部分。
2. 确认作者和机构对代码的权属，选择开源许可证；当前没有替作者选定许可证。
3. 解压纯代码包到新目录，先读README；保留`docs/INPUT_FILES.csv`的数据版本说明，数据本身由读者依规申请。
4. 如希望公开汇总参考附件，另行核对数据方及机构条件后决定，不能把整个工作目录直接上传。
5. 补充真实作者、论文引用、正式版本号及可用的仓库链接，随后再发布。

本地创建版本控制可使用：

```powershell
git init
git add README.md README_中文.md LICENSE_STATUS.md .gitignore requirements.txt config.example.json run_pipeline.py src tests docs provenance ARCHIVE_MANIFEST.json
git status --short
git diff --cached --stat
```

以上命令不会远程上传。审阅暂存清单后再由作者提交和设置真实远程地址。不要用本机配置替换示例后强制加入版本控制；不要上传`outputs/`中的任何拟合状态、日志或中间结果。临床效用尚未建立，应保留README中的研究范围与结果局限。

归档清单描述的是压缩包生成时的文件。后续有意修改代码后，应更新相应来源适配记录与版本，而不是删除校验逻辑来绕过不一致。哈希验证证明文件一致性，不证明方法、伦理或临床结论正确。
