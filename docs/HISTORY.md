# LifeMate development history

[Original team revisions](https://github.com/UnternAI/ZAIC2026-LifeMate/commits/team-history-2026/) · [Branches](https://github.com/UnternAI/ZAIC2026-LifeMate/branches/all) · [Releases](https://github.com/UnternAI/ZAIC2026-LifeMate/releases) · [Public pull requests](https://github.com/UnternAI/ZAIC2026-LifeMate/pulls?q=is%3Apr+is%3Amerged)

Team TrustedAI recorded **1,680 commits** on the original main branch, including **239 merges**. The [team-history-2026](https://github.com/UnternAI/ZAIC2026-LifeMate/tree/team-history-2026) tag marks the end of that sequence. Release packaging and documentation follow it on main.

The public history preserves both Git dates and the parent relationships of the team revisions. Authors use team identities and GitHub noreply addresses. Commit messages and some branch names were rewritten. Of the original 1,680 revisions, 853 have a published file change relative to the first parent and 827 retain only metadata.

The organisers’ datasets, generated training examples, private prompts, infrastructure settings and review conversations are excluded. The [research directory](../research/) includes experiments and historical test code. Only source sections that can be published are retained. Some research modules are incomplete because fixtures, prompts, dependencies and configuration were removed. The supported smoke tests live in [tests](../tests/). Use the [release instructions](RUN.md) for the supported inference path.

| Team member | Original commits including merges | Original PRs |
|---|---:|---:|
| Nguyễn Chí Nguyện | 82 | 18 |
| Võ Hoàng Minh Trí | 399 | 13 |
| Nguyễn Trung Hậu | 217 | 43 |
| Lê Văn Duy | 982 | 39 |

## Checkpoints

| Snapshot | Purpose |
|---|---|
| [RC3, epoch 4](https://github.com/UnternAI/ZAIC2026-LifeMate/tree/v9-aod2-rc3-e4) | Source at the fourth epoch of the third candidate |
| [R0, epoch 3](https://github.com/UnternAI/ZAIC2026-LifeMate/tree/v9-aod2-r0-e3) | Source for the third-epoch R0 experiment on its original side branch |
| [Final t_3m](https://github.com/UnternAI/ZAIC2026-LifeMate/releases/tag/v9-aod2-t3m-final) | Three-run merge, with verified download and merge scripts in the release |

## Pull requests

The table covers **106 merged, 3 closed and 4 open** at capture. Numbers, states and change counts come from the original project. Counts include files excluded from the published history. Summaries are rewritten. Each merged entry links to its corresponding filtered revision. The 20 separate release comparisons have their own GitHub numbers and dates.

| Original PR | Summary | Author | Opened (UTC) | Status | Commits | Files | Public PR |
|---:|---|---|---|---|---:|---:|---|
| 1 | [Simplify project guidance and remove stale examples](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/f822ab072c9b5493d4052bb7db7191ed90fe3346) | Lê Văn Duy | 2026-10-27 18:31 | Merged | 3 | 19 | — |
| 2 | [Fine-tune the first graph-based agent and test generalisation to held-out apps](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/1f71d2e3244761e1239ed6c96c707a406ab99e66) | Nguyễn Chí Nguyện | 2026-10-29 15:59 | Merged | 1 | 82 | — |
| 3 | [Benchmark the third agent experiment](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/e9bc2eb0990399dada65c2ff4d380190edcee818) | Lê Văn Duy | 2026-10-29 16:20 | Merged | 7 | 25 | — |
| 4 | [Combine early agent experiments and evaluation notes](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/279349743f21fbd0703c8d7eb791d50fd0143947) | Lê Văn Duy | 2026-10-29 16:37 | Merged | 60 | 159 | — |
| 5 | [Compare core agent behaviour with the evaluation rules](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/cfda40947c447edce2d87529e09a37a3dc63911c) | Nguyễn Chí Nguyện | 2026-11-01 10:05 | Merged | 2 | 4 | — |
| 6 | [Combine two speech recognisers and compare their outputs](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/55d33ea6d31d9b41a9ef959af58a8e8440a2cade) | Nguyễn Chí Nguyện | 2026-11-07 07:22 | Merged | 4 | 26 | — |
| 7 | [Bring together teacher experiments and time resolution research](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/081ace5497eb19b6c525a215304696b7664b22be) | Nguyễn Trung Hậu | 2026-11-08 08:55 | Merged | 16 | 77 | — |
| 8 | [Keep model artefacts in sync with source revisions](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/ca79d67d52a96b1a3305a8835e59485a90ac3344) | Lê Văn Duy | 2026-11-08 10:15 | Merged | 6 | 18 | — |
| 9 | [Add optional checks for missing arguments and incomplete tasks](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/cd66312c047500965545db20c04f87e237100d11) | Nguyễn Trung Hậu | 2026-11-08 18:10 | Merged | 1 | 13 | — |
| 10 | [Evaluate the first speech-to-agent pipeline on a held-out split](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/4f048a1397d0fd6398630f7896dcc75aa396e719) | Nguyễn Chí Nguyện | 2026-11-09 00:42 | Merged | 1 | 30 | — |
| 11 | [Bootstrap verified example generation from configuration](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/6a8e11f0e3f05162af840f8770cc5add4bc061f0) | Lê Văn Duy | 2026-11-09 03:55 | Merged | 4 | 94 | — |
| 12 | [Develop the example generation pipeline](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/5a20e702361832151e9e59e1b5efea89dbb0ccc5) | Lê Văn Duy | 2026-11-09 10:04 | Merged | 7 | 179 | — |
| 13 | [Record teacher recipes and track example provenance](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/abd807299cab6ce87142287e225c8ba1ed76d672) | Nguyễn Trung Hậu | 2026-11-10 03:20 | Merged | 5 | 25 | — |
| 14 | [Document the development artefact workflow](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/2ee025955026dae131db90734feafeda8c9b393d) | Lê Văn Duy | 2026-11-10 04:24 | Merged | 1 | 2 | — |
| 15 | [Add preparation and optional rules to the validation step](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/58d73cf300fad1c0bd77ce42faffe8f8da60969b) | Nguyễn Trung Hậu | 2026-11-10 12:04 | Merged | 5 | 3 | — |
| 16 | [Check the source of free-text answers](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/1bc14f5b7204b27c3fe8f8d9098734dc7f6a8be5) | Nguyễn Trung Hậu | 2026-11-10 12:09 | Merged | 5 | 4 | — |
| 17 | [Flag clarification questions that can be answered from context](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/915cc03ecf3b389559d6a45541e8fd41ace36161) | Nguyễn Trung Hậu | 2026-11-10 12:18 | Merged | 22 | 10 | — |
| 18 | [Document the scope of training and specification evidence](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/0a67751bfcb2cfede7eb7db59667121e8344eccb) | Nguyễn Trung Hậu | 2026-11-10 12:57 | Merged | 3 | 2 | — |
| 19 | [Restore domain definitions with training-only validation](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/37190edad9974c1ae3c851e3a084c86ce645fb62) | Nguyễn Trung Hậu | 2026-11-10 13:12 | Merged | 13 | 15 | — |
| 20 | Package a rule for requesting missing required fields | Nguyễn Trung Hậu | 2026-11-10 14:16 | Closed | 9 | 4 | — |
| 21 | [Preserve raw speech evidence and bound correction attempts](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/d189fce4ae53769ececf831f0f2735af4dc5a902) | Nguyễn Chí Nguyện | 2026-11-10 14:25 | Merged | 11 | 33 | [#1](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/1) |
| 22 | [Restrict name checks to the training catalogue](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/2686634bc0376d45e23370ffea995ce44d9c291b) | Nguyễn Trung Hậu | 2026-11-10 14:43 | Merged | 2 | 4 | — |
| 23 | [Include domain definitions in the configuration checksum](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/c4b6ebe0069f114764e747707fe85e50f8266777) | Nguyễn Trung Hậu | 2026-11-10 14:53 | Merged | 1 | 5 | — |
| 24 | [Share catalogue validation across generators](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/eecf1366b1df391913919fddca5386940fdd21f1) | Nguyễn Trung Hậu | 2026-11-10 14:59 | Merged | 2 | 8 | — |
| 25 | [Standardise domain checksums for reusable results](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/36991a62624cf8986509ecfe252b538d5f43bc0a) | Nguyễn Trung Hậu | 2026-11-10 15:04 | Merged | 2 | 8 | — |
| 26 | [Distinguish speech corrections from text examples during training](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/ba399d40cf8b3b16069d57c070e0819ea9c527f2) | Nguyễn Trung Hậu | 2026-11-10 15:11 | Merged | 1 | 3 | — |
| 27 | [Validate catalogue paths in the shared generator](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/51cb8372a07c943d3c839fd172eaabf7da90a6c6) | Nguyễn Trung Hậu | 2026-11-10 15:28 | Merged | 1 | 6 | — |
| 28 | [Handle failures when reading domain checksums](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/9150f39166a16d816c814244fb0dc9fe7c81e359) | Nguyễn Trung Hậu | 2026-11-10 15:30 | Merged | 2 | 3 | — |
| 29 | [Test catalogue errors and input classification](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/3f12e51fab7299c1ccb48f5696c63d7e0d72c100) | Nguyễn Trung Hậu | 2026-11-10 15:31 | Merged | 3 | 3 | — |
| 30 | [Integrate optional reasoning checks into example generation](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/72ef94b863bb04457cdb69f01fbc007b02db8f95) | Nguyễn Trung Hậu | 2026-11-10 15:31 | Merged | 27 | 40 | — |
| 31 | [Document how validation modules fit together](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/1f1870c7bff5fc7db92ecf82a6f76623756de733) | Nguyễn Trung Hậu | 2026-11-10 15:38 | Merged | 3 | 2 | — |
| 32 | [Expand the index of validation modules](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/095496251e7435554920b3366e8fcba77ca90a9c) | Nguyễn Trung Hậu | 2026-11-10 15:46 | Merged | 2 | 1 | — |
| 33 | [Generate clarification turns for ambiguous references](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/bf4ce7482635fc851f91b5ef01dae7a50a220560) | Nguyễn Trung Hậu | 2026-11-10 16:18 | Merged | 4 | 3 | — |
| 34 | [Compare speech checkpoints and categorise recognition errors](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/c465ac4683704aceb24fdb5b3244f7f53c2371a8) | Nguyễn Chí Nguyện | 2026-11-10 18:26 | Merged | 4 | 19 | — |
| 35 | [Repair reasoning traces and evaluate prompts blind](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/b0b5e6850706674e9d612adb4ad694462ec45a48) | Lê Văn Duy | 2026-11-10 18:48 | Merged | 5 | 32 | — |
| 36 | [Organise shared reasoning modules](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/cad2b9895a36f270ea7eab80f15fadd9ae72cf04) | Lê Văn Duy | 2026-11-10 18:52 | Merged | 1 | 27 | — |
| 37 | [Separate reasoning agents into individual packages](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/d30ab661f1179814233ccaea7db521e7b52b0fdf) | Lê Văn Duy | 2026-11-10 18:55 | Merged | 1 | 22 | — |
| 38 | [Extract data contracts and simplify package layout](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/dbf33a514a1ebcc9f85f58023fafb5267dc13c38) | Lê Văn Duy | 2026-11-10 19:00 | Merged | 1 | 24 | — |
| 39 | [Refine optional prompts for reasoning](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/2e2b9aba3b47e1cc9f6a0c9d3ee0c6867f5ab1cc) | Lê Văn Duy | 2026-11-10 19:30 | Merged | 2 | 6 | — |
| 40 | [Combine lookup tuning with completion diagnostics](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/03fa25e12a4a553195eab7bbe349fcf8ebca9b9c) | Lê Văn Duy | 2026-11-10 20:59 | Merged | 5 | 17 | — |
| 41 | [Reconcile archived development branches](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/19843609e3290fff62016a2d09601c6e2e02e6e7) | Lê Văn Duy | 2026-11-10 21:15 | Merged | 92 | 220 | — |
| 42 | [Integrate two generation experiments into shared modules](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/120b6a31362c171890b1a12baa46eccb8224a8d5) | Nguyễn Trung Hậu | 2026-11-11 02:10 | Merged | 4 | 34 | — |
| 43 | [Resolve outstanding integration conflicts](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/02e2461541f9a86c164a062c07492079ea0a0e33) | Lê Văn Duy | 2026-11-11 03:20 | Merged | 31 | 57 | — |
| 44 | [Run subprocess tests with the active Python interpreter](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/53cfb74032d72a5df0599498f046a3a2700d10d1) | Nguyễn Trung Hậu | 2026-11-11 04:04 | Merged | 1 | 2 | — |
| 45 | [Align semantic roles with the shared example format](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/1485c3efb962a64316f4aab944016af12cb4c397) | Lê Văn Duy | 2026-11-11 04:44 | Merged | 1 | 14 | — |
| 46 | [Move reasoning into the common generation pipeline](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/120b524c354a8125227c43b35c9dc4eec4c6ecfa) | Lê Văn Duy | 2026-11-11 05:19 | Merged | 1 | 14 | — |
| 47 | [Catalogue teacher examples for time and fidelity checks](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/79a5d6bac29aa449e5dab0d3ce7b561a4a66a1dc) | Nguyễn Trung Hậu | 2026-11-11 05:33 | Merged | 1 | 1 | — |
| 49 | [Add model clients and resumable teacher runs](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/c1299b506189e9d2ce3a69245013cbfa5385cb27) | Nguyễn Trung Hậu | 2026-11-11 06:55 | Merged | 3 | 18 | — |
| 50 | [Ground empty lookup results in speech and the scope of a name](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/201fcd8afcd71f66f6b98de28f90ee3dfca142bb) | Lê Văn Duy | 2026-11-11 07:17 | Merged | 1 | 16 | — |
| 51 | [Document teacher execution and the flow of examples](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/24514505f22ac875cec4d6f4da59229de0c3cbd9) | Nguyễn Trung Hậu | 2026-11-11 07:17 | Merged | 1 | 7 | — |
| 52 | Compare action and clarification decisions after blind review | Lê Văn Duy | 2026-11-11 07:22 | Closed | 6 | 15 | — |
| 53 | [Check for hidden instructions in generated examples](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/68812173e51328e2d1549e4e918f99fbbb69d0c6) | Nguyễn Trung Hậu | 2026-11-11 07:58 | Merged | 1 | 10 | — |
| 54 | [Add a common client interface for model calls](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/4c50550d4a53bbf575630c4ddcf38b8d788f2bb6) | Nguyễn Trung Hậu | 2026-11-11 08:07 | Merged | 1 | 8 | — |
| 55 | [Document measured request limits](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/d471a26949212f4e22f5cc2ba14370a3dab80d00) | Nguyễn Trung Hậu | 2026-11-11 08:32 | Merged | 1 | 1 | — |
| 56 | [Clarify how request limits apply](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/0d10a177ea4ecc4b952c3a56eee1d142452d16c6) | Nguyễn Trung Hậu | 2026-11-11 08:42 | Merged | 2 | 1 | — |
| 57 | [Track a follow-up teacher evaluation](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/5e3231c243b9d98d3b8a45c9999b03cfc76dc54d) | Nguyễn Trung Hậu | 2026-11-11 08:56 | Merged | 1 | 2 | — |
| 58 | [Check read operations and final decisions against observed results](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/37c51b576fee870856c1da6983db0cdc8851a383) | Lê Văn Duy | 2026-11-11 09:49 | Merged | 2 | 25 | — |
| 59 | [Evaluate hotwords in an isolated speech recognition run](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/1a708c05c9c5dcb63d21f71291e2d0fb8dfec069) | Nguyễn Chí Nguyện | 2026-11-11 12:51 | Merged | 13 | 42 | [#2](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/2) |
| 60 | [Audit speech provenance and bound generation feedback](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/eb1fc2087d1acb1ccd38f094d74eacc3bd391371) | Lê Văn Duy | 2026-11-11 13:37 | Merged | 7 | 39 | — |
| 61 | [Separate prompt versions and feedback between experiments](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/5c538c272951e95f1fe364ad5a834681c2396d66) | Lê Văn Duy | 2026-11-11 16:40 | Merged | 4 | 64 | — |
| 62 | [Map dependencies between development tools](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/e439192ee1a5da0def019f71d9716edf7f2fe010) | Lê Văn Duy | 2026-11-11 17:00 | Merged | 2 | 10 | — |
| 63 | [Compare evidence used by the student model](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/fdcdd2d9870a2af925fd471056b0886efc79fcfe) | Lê Văn Duy | 2026-11-11 18:11 | Merged | 2 | 2 | — |
| 64 | [Standardise generation settings and prompt traceability](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/2ad70adfa2c544fb28893ffde629af3fc0866809) | Lê Văn Duy | 2026-11-11 18:24 | Merged | 11 | 677 | — |
| 65 | [Add regression checks for the generation pipeline](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/6f688414e544d89d3eb1a537937546bf20c98d6d) | Lê Văn Duy | 2026-11-11 18:34 | Merged | 1 | 4 | — |
| 66 | [Configure prompt selection from the command line](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/648b80434b8b45473944df094b9b56e63a87380b) | Lê Văn Duy | 2026-11-11 19:27 | Merged | 14 | 43 | — |
| 67 | [Combine blind reviews while preserving earlier assessments](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/a6af6cfc573da86530ccbfd9d9f9ae17cc645c43) | Lê Văn Duy | 2026-11-11 19:51 | Merged | 2 | 17 | — |
| 68 | [Expose candidate settings for two training variants](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/39de587c3a82ba428a4cc1d425ad4d8709d47e87) | Lê Văn Duy | 2026-11-11 20:03 | Merged | 2 | 8 | — |
| 69 | [Add evidence checks and adjudicate conflicting feedback](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/798c964f35091267168efbcc450efc11a0c3079e) | Lê Văn Duy | 2026-11-11 20:18 | Merged | 13 | 85 | — |
| 70 | [Track checker provenance and review outputs](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/7a9246355679a507d6d7dc91c8bf86c66c95d52d) | Lê Văn Duy | 2026-11-11 20:21 | Merged | 9 | 20 | — |
| 71 | [Rank contextual hotwords with Underthesea](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/60ace365b30dfaef0f7655fdcfdf93849be1f514) | Nguyễn Chí Nguyện | 2026-11-12 01:02 | Merged | 17 | 56 | [#3](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/3) |
| 73 | [Switch prompts and align reasoning formats across agents](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/3a19356827bd7a2735c3c4db44535f1bee115a38) | Võ Hoàng Minh Trí | 2026-11-12 07:50 | Merged | 30 | 55 | — |
| 76 | [Explore synthetic dialogue generation](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/071a8c1e86a832bd1395b1bcfb5e0e56d319d6e1) | Nguyễn Trung Hậu | 2026-11-12 14:16 | Merged | 47 | 77 | — |
| 79 | [Render one transcript on agreement and two on disagreement](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/af8b71878b79beacfbfcb9cd8f5a78249b9b8e9f) | Nguyễn Chí Nguyện | 2026-11-12 21:12 | Merged | 1 | 7 | [#4](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/4) |
| 81 | [Match the speech format used in training to inference](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/97384334444eda281f97ec601d3482b3e8f1a665) | Nguyễn Chí Nguyện | 2026-11-13 06:22 | Merged | 1 | 7 | [#5](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/5) |
| 82 | [Batch and cache the supervised training loader](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/ac97d1fe43e24e53186948bf7ebcc0c82eca9376) | Nguyễn Chí Nguyện | 2026-11-13 06:52 | Merged | 1 | 5 | [#6](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/6) |
| 83 | [Weight individual loss terms and stratify sampling](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/e6790f054cebf4fed943015610d5d7bf4ca5b482) | Nguyễn Chí Nguyện | 2026-11-13 08:50 | Merged | 4 | 9 | [#7](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/7) |
| 85 | [Set a four-epoch training schedule](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/4ff2ffccb1e9f148d0d11146a73d33b9cd0e0de3) | Nguyễn Chí Nguyện | 2026-11-13 10:27 | Merged | 2 | 2 | — |
| 86 | [Validate LoRA updates after warmup and save each epoch](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/77718f1cc61a947161cfb998cf9de57139016be5) | Nguyễn Chí Nguyện | 2026-11-13 10:48 | Merged | 2 | 6 | [#8](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/8) |
| 87 | [Extend the calendar expression resolver](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/9efed750945a47b0018c83b9c59cad78af567dfa) | Võ Hoàng Minh Trí | 2026-11-13 15:52 | Merged | 1 | 8 | — |
| 88 | [Resume training and support warm starts](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/e0a8ed4d8c0b2de6847575752f6201f30705575f) | Nguyễn Chí Nguyện | 2026-11-13 16:31 | Merged | 1 | 8 | [#9](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/9) |
| 89 | [Handle exact time expressions and periods preceding a date](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/a26d71b691d1c483187a0dcf35a029315143dcc0) | Võ Hoàng Minh Trí | 2026-11-13 17:01 | Merged | 1 | 2 | — |
| 90 | [Integrate the new runtime and preserve earlier agent compatibility](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/22a0993bff0dcdf47b3943183380a675d33c39b4) | Lê Văn Duy | 2026-11-13 17:09 | Merged | 90 | 205 | [#10](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/10) |
| 91 | [Name agent components by their runtime roles](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/3bbd0a1e7eb0e628d60bfb5dd0c6e31188d35140) | Lê Văn Duy | 2026-11-13 17:18 | Merged | 1 | 23 | [#11](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/11) |
| 92 | Audit the integrated solution | Lê Văn Duy | 2026-11-13 18:19 | Open | 11 | 33 | — |
| 93 | [Group authored examples into related families](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/6b68a8877aa0098fc662e499f668e256b033611c) | Lê Văn Duy | 2026-11-13 18:27 | Merged | 12 | 25 | — |
| 94 | Leave uncertain time expressions unresolved | Võ Hoàng Minh Trí | 2026-11-13 19:30 | Closed | 1 | 2 | — |
| 95 | [Record the fourth-epoch evaluation for the third candidate](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/76f10bd8228390dbcb261f3717933fe4455097ab) | Võ Hoàng Minh Trí | 2026-11-13 20:03 | Merged | 2 | 3 | — |
| 96 | [Pin the third candidate at epoch four](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/10e581c0b4ffb59f07e9b3daf5f63acc339adb68) | Võ Hoàng Minh Trí | 2026-11-13 20:38 | Merged | 1 | 3 | — |
| 97 | [Replay earlier examples during continued training](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/d6d775339600a9e26c277de910c7d6782075bc37) | Nguyễn Chí Nguyện | 2026-11-13 21:45 | Merged | 1 | 10 | [#12](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/12) |
| 98 | [Limit the container build to inference dependencies](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/88f6cf9f4e27e4ba53abc65564281aa7614fb934) | Nguyễn Trung Hậu | 2026-11-14 02:59 | Merged | 1 | 2 | — |
| 99 | [Document the container run and compare evaluation scores](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/6caa7b0502404e21f2f2bcf5fe66ff4d31ebf7f1) | Nguyễn Trung Hậu | 2026-11-14 04:22 | Merged | 2 | 6 | — |
| 100 | [Add notebook support for container testing](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/2d9cbd448118b53a7b2ae61aefbe414ef9bfbad2) | Nguyễn Trung Hậu | 2026-11-14 04:28 | Merged | 1 | 2 | — |
| 101 | [Investigate the gap between two evaluation runs](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/e9498714ccec98a1e6c19ad034aaba8ff7df103f) | Nguyễn Trung Hậu | 2026-11-14 04:54 | Merged | 2 | 2 | — |
| 102 | [Compare speech transcripts across evaluation environments](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/68e73cb4b6124ece36cc456b79ee467555bb9883) | Nguyễn Trung Hậu | 2026-11-14 06:24 | Merged | 1 | 2 | — |
| 103 | [Draft the training recipe and reproduction guide](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/be1237a7e287dabaa2c5a52874606d59a2447e23) | Nguyễn Trung Hậu | 2026-11-14 06:34 | Merged | 1 | 10 | — |
| 104 | [Use FP32 for Whisper decoding](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/cad7c61f338b6319116b8393cd894451e45eac0f) | Nguyễn Chí Nguyện | 2026-11-14 08:05 | Merged | 2 | 6 | [#13](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/13) |
| 105 | [Review how training inputs and adapters were packaged](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/7eb6fd1b850388fcdf739182aeb2bb433ddb0d06) | Nguyễn Trung Hậu | 2026-11-14 08:59 | Merged | 2 | 6 | — |
| 106 | [Preserve words spoken by the user in teacher hints](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/0b2a5f38a98f0a9f904becf04ffbef4239570425) | Võ Hoàng Minh Trí | 2026-11-14 13:07 | Merged | 1 | 7 | — |
| 107 | [Generate reasoning traces in the training input format](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/c74c065a77c5c6c31499006730bfa4a21b8f95a7) | Võ Hoàng Minh Trí | 2026-11-14 14:04 | Merged | 1 | 6 | — |
| 108 | [Document the second and third candidate training recipes](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/ee6f140e662b6194fc383275c9aeb3c2d8c15647) | Võ Hoàng Minh Trí | 2026-11-14 14:18 | Merged | 1 | 9 | — |
| 109 | Retry temporary failures during teacher generation | Nguyễn Trung Hậu | 2026-11-14 15:21 | Open | 1 | 7 | — |
| 110 | [Review packaging for speech training inputs](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/a5ff0fbed03e10c0263b5ae4aff04219d36a4cf9) | Nguyễn Trung Hậu | 2026-11-14 16:33 | Merged | 4 | 10 | — |
| 111 | [Evaluate a long-reasoning training variant](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/2ae04791bbfd6ab1f9841c88352596df59ef3e35) | Võ Hoàng Minh Trí | 2026-11-14 16:33 | Merged | 1 | 4 | — |
| 112 | [Pin dependencies and narrow the runtime weight selection](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/a73be5444c04fdf252a59f2ee24ab583903a3b49) | Nguyễn Trung Hậu | 2026-11-14 18:15 | Merged | 9 | 8 | [#17](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/17) |
| 113 | [Make activation checkpointing configurable](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/f88cc6fe9af59edeeac0731535e4c4b9f1e1f3d1) | Võ Hoàng Minh Trí | 2026-11-14 19:02 | Merged | 1 | 3 | [#14](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/14) |
| 114 | [Select evaluation splits and individual cases](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/29478c5925e46d8a78949f745d990963ba2af55f) | Võ Hoàng Minh Trí | 2026-11-14 22:10 | Merged | 1 | 1 | — |
| 115 | [Resolve calendar expressions in context](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/92a23a00f2d6afe29a20853373a4ed424fb3c486) | Võ Hoàng Minh Trí | 2026-11-15 15:02 | Merged | 1 | 5 | [#15](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/15) |
| 116 | [Extend the rules for spoken time in Vietnamese](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/9b1db812a155e03541482e88377726001026c99d) | Nguyễn Chí Nguyện | 2026-11-15 17:59 | Merged | 1 | 11 | [#16](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/16) |
| 117 | Package the final adapter configuration for offline inference | Nguyễn Trung Hậu | 2026-11-15 18:29 | Open | 10 | 15 | [#18](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/18) |
| 118 | Select the three-run merge as the final language model | Lê Văn Duy | 2026-11-16 08:38 | Open | 2 | 9 | [#19](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/19) |
| 119 | [Draft the poster narrative and architecture diagram](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/e09d9db9596382f50558552e8d4d133c261eea56) | Lê Văn Duy | 2026-12-05 19:09 | Merged | 32 | 35 | — |
| 120 | [Prepare the competition poster for publication](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/ef089d28c49c07f9b43079d0051792fde393151f) | Lê Văn Duy | 2026-12-08 04:28 | Merged | 84 | 87 | — |
| 121 | [Revise the poster layout and visual explanation](https://github.com/UnternAI/ZAIC2026-LifeMate/commit/264d37fae38afd9980c3220fb2c41fd206d4b5af) | Lê Văn Duy | 2026-12-08 08:18 | Merged | 1 | 22 | [#20](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/20) |
