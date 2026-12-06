# Code Inventory

This inventory covers every non-ignored file in the AetherSearch GitHub
release. Model weights, optimizer checkpoints, eval result bundles, report
archives, and runtime snapshots are not included.

Generated UTC: `2026-12-06T07:56:27Z`

## Summary

- `assets`: `12` files, `850212` bytes
- `configs`: `26` files, `47407` bytes
- `docs`: `8` files, `165973` bytes
- `documentation`: `4` files, `60657` bytes
- `dpo`: `13` files, `162412` bytes
- `environment`: `6` files, `15243` bytes
- `recipes`: `3` files, `8932` bytes
- `repo_root`: `3` files, `1683` bytes
- `runtime_assets`: `4` files, `33712` bytes
- `scripts`: `18` files, `76769` bytes
- `sft`: `45` files, `620818` bytes
- `src`: `90` files, `1328835` bytes
- `tests`: `62` files, `582856` bytes
- `third_party`: `5` files, `126026` bytes

## Files

### assets

| path | bytes | sha256 |
|---|---:|---|
| `assets/README.md` | 2061 | `3c22a326b732c9da6df2748a9532ef15b7669fc06784508759eb98cb0be6f722` |
| `assets/aethersearch-mark.svg` | 824 | `5e3e0105c3db839d15b775155f8c19e02a5982d9ad01c9c57b0e4a9bfbd0f467` |
| `assets/aethersearch-method.svg` | 6873 | `cfacf3d9cad32b22cde52b0d1eadcddaedefc949fa887480cc0ee9bea1c4a6f9` |
| `assets/figures/over-search-conditional-correction.png` | 179104 | `26913420ffdff6f8cb979f9c5ba25184f239f3be4a3beca8efa5bfc59c58a0fb` |
| `assets/figures/over-search-conditional-correction.svg` | 23237 | `e38be54e2215bf5cca624227b71948f9a3053fdd0f76e7a470f896913a45010b` |
| `assets/figures/search-credit-boundaries.png` | 249479 | `9013949ae91c56ae616966126bbdf21d9f7a9a8d2fdde2cedddbf18af679152b` |
| `assets/figures/search-credit-boundaries.svg` | 43150 | `b010c913d560ad67457bc635e8efb70b54c5f4e04446bf27d275745b7ea56fb9` |
| `assets/figures/search-credit-delayed-return.png` | 137935 | `ff3363b25dc4b8db041c014f6294ee2548750854edc7ed4bf77a76c16dfdd4e7` |
| `assets/figures/search-credit-delayed-return.svg` | 18273 | `4b0a5e94f3e8db0ce7058a27e1f85f0b041695106d4041e7fa75fea69c65b87c` |
| `assets/figures/search-credit-same-depth.png` | 157219 | `45ef99e40996e8294db263311e33a04aa3d92e800c3598eaa29909d1577e7ed2` |
| `assets/figures/search-credit-same-depth.svg` | 25332 | `449750afa2c720d6b03b73311886d30f67d1a1d2996e358403de278620d188cc` |
| `assets/rl-dpo-alternating.svg` | 6725 | `6cf87976cefe0f70fcfbbeff74a56ea5c8431d29e612c0c8a58b2227c755f102` |

### configs

| path | bytes | sha256 |
|---|---:|---|
| `configs/README.md` | 5975 | `6466ae8b823267829ec2b40d8fc8a594165c510821e131b44a686ae1ac536621` |
| `configs/assets/aethersearch_release_v1.yaml` | 4025 | `41daca49edc09f5e849dfde26e777df4788708b83f25ebd2327d74cb78c49872` |
| `configs/base.yaml` | 6388 | `ebc6ff1df76ceb25ae1678da65247fe15401dc52383a4d9f54f8559e4c10d083` |
| `configs/exact_ig.yaml` | 4274 | `8c8c7df092024d772afc4684c98158b54cd1ef2639236c1a2a284afcd50d8351` |
| `configs/exact_ig_fast_path_audit_status.json` | 1107 | `de7b1386e33e9743f930cb398c39e6445055fda1a95cddc761e3d9bc184ff8c8` |
| `configs/forced_refill_96_test.yaml` | 84 | `41da07ebaf0143c99c123cc4f63dcba01fbbda5d1969402c6b0ab985f4b97427` |
| `configs/formal_resume_u20_3rank.yaml` | 436 | `a86e58cef9cf5f890753ec6c5208ec95246c01d49010f023c21d6ba0e3ed3445` |
| `configs/formal_resume_u20_3rank_48cpu.yaml` | 681 | `8ef0bf99193d25f49797dae54853aa3500f0b7819ac62ffc32d30aa4df583949` |
| `configs/formal_resume_u20_to_u500.yaml` | 1618 | `3b481cff0555b3e68914d00cebbfbce116c2ddb1e59274ebbe838dc301652bac` |
| `configs/formal_train.yaml` | 3257 | `fddf68ed0f86dcba5cda013e4300214579418ed7dfc74bc176613e2a8d3baf1a` |
| `configs/formal_train_answer_only_ragen2_mica_ig_v1.yaml` | 1850 | `158994061cb49f31453164f6cffbc65cb4ea6bd99607fe615646c501fc29e783` |
| `configs/formal_train_answer_only_ragen2_paper_mica_ig_v1.yaml` | 233 | `96ce72b40d0bccbb6a8e5683d55db8fd78ddf0500958c88876e0f7cd17dca925` |
| `configs/formal_train_role_localized_gate.yaml` | 1404 | `77f0ce4dee74c0db2aab35bc231aefb604dc9d0d0740dbf4fad75cee0a3f1a84` |
| `configs/gate_calibration_role_localized.yaml` | 1407 | `24fa289f30a1a69d2e728d081058fde996d59e37bf2cd4afa9d6b1497dc16481` |
| `configs/hardware/4x48gb_3rl.yaml` | 748 | `11aa3ae1437984407608f63d4bfe51c7c987580504313cd0fcaa9bf0b2c73983` |
| `configs/hardware/5x48gb_4rl.yaml` | 544 | `29651df5dc0f96933102b6e823fc0bc2891192b7d3f18c2f39c991be78eaf91a` |
| `configs/hardware_5x48gb.yaml` | 2300 | `61dfd6ebaeaceb016bf6186e652b26b7d295d5d7adbe00408d8140965305b154` |
| `configs/logging.yaml` | 1453 | `a99714975cde889e473268910201fb9cf16ee0e7139de7833db267dbdf7a10ec` |
| `configs/pilot_20_final.yaml` | 4239 | `f6ccf9555b8351810c99a2c08e6f689f12bcdbd4977834211ec69d13aceeda8c` |
| `configs/qualification/official_4x48gb_v1.yaml` | 480 | `38718404a1274be50e17b6f8bec420a9b5dbe52e2c1e607c228689c5d1e2b289` |
| `configs/retriever_external.yaml` | 629 | `31a76ac7f5742efe3be9c2f9ac310b6080626b2db0d4050bc0c3545edd33fb77` |
| `configs/runtime/verl_fsdp2_vllm_4x48_reference.yaml` | 2383 | `d3f4667f38d26ed3980bf8d7f0f2ea88d021a76ed519ba18146795c3c80cc8fa` |
| `configs/runtime/verl_fsdp2_vllm_5x48_overrides.yaml` | 52 | `02171d1b1d7189774225b3ef9883c3263bccb5123d9527d067b2a3a0ebb18d35` |
| `configs/update_stages.yaml` | 1194 | `5a4c9603e68898708d1d4ed82912ee9892ab3c584e8693842437c684f65ad580` |
| `configs/verl_agent_loop.yaml` | 305 | `f352dfe4704acd938871946ae01678d72cfe92907ab2c31a7ee42dd55b8e3734` |
| `configs/verl_agent_loop_role_localized_gate.yaml` | 341 | `c7377ae6e30859cb5ff1cb9e5481dc79317fd795d4026aaddf0887172b3fa27c` |

### docs

| path | bytes | sha256 |
|---|---:|---|
| `docs/data/over-search-conditional-examples.csv` | 2542 | `f59b2b84b69dda908f76f6c6aa9980b096dff3579f7b00af923cebf23991f40f` |
| `docs/data/search-credit-u325-peers.csv` | 12343 | `6a40909b5ecac065d5409716a57c1ab28b3903ec9a8cf8298f2bf02a1aad8d77` |
| `docs/data/search-credit-u325-trajectories.json` | 85428 | `def76c9035cd64b443d65914911c9b760eeff0e3fb2ca804367e3ff161d229fb` |
| `docs/over-search-improvement.md` | 18878 | `8e650cba0e4f483431ac4e6a640d701e074f3c1a4cd5436cbaefc31f636e173a` |
| `docs/rl-dpo-alternating-improvement.md` | 11824 | `f0115f479c6e0bb44ae4d37053b6efc084db0f3925426122c29e184df373ba7f` |
| `docs/scripts/build_over_search_illustration.py` | 4564 | `899b312365ae4481d1676dec3165b3b1d95ee9bdfc72339c90fa39077d72c83e` |
| `docs/scripts/build_search_credit_figures.py` | 10966 | `57203f19203c65612e437210f5de3397cdbe60976dd0e1184a993324c609b2c9` |
| `docs/search-credit-case-study.md` | 19428 | `6dbbd0011c9936e393aa7c2452e2e7e302b540e2cd0ff34d2dfddf062b1a458b` |

### documentation

| path | bytes | sha256 |
|---|---:|---|
| `EXTERNAL_ASSETS.md` | 8134 | `5f2fd74524244100deb09fb2b706d2b72130631671c1e6d827a26aa4103cffb4` |
| `README.md` | 42486 | `b201fd74ddf1005374c73cef295106343808f06dd41abe82fabb6f560783a593` |
| `THIRD_PARTY_NOTICES.md` | 6098 | `f5eb49726de47e3ad7b3897840482d5aee7c854fc1921465e77cf8ff03dae682` |
| `TRAINING_REPRODUCTION.md` | 3939 | `697ea725f9634ccbf50405a536ecabeff256d5c7933850331d96803d4af53f97` |

### dpo

| path | bytes | sha256 |
|---|---:|---|
| `dpo/ATTRIBUTION.md` | 2720 | `e5b2efa91817590bf764a5eb753b3728ca9599a74d6f5778bc65c1f356abae3b` |
| `dpo/README.md` | 34831 | `38400cfa6ec9b9cdb8d580e37f62c096509b77c856c2981c9402c2d41ce1a62f` |
| `dpo/checksums.sha256` | 319 | `83402439fa2858f8ca52e32b7cc7e826038f6a9c1dbc45f4e852a3c46d0a9d1a` |
| `dpo/configs/ds_zero3_bf16.json` | 569 | `41e04c1a169b122eb058f1018edba49648f8c1ebd8f732751c279e10d0d981f9` |
| `dpo/dataset_manifest.json` | 2529 | `0ee034122d6ad3b88580ed3923658f4e1cc3aaa53504b7dce3c3483cc8a8f676` |
| `dpo/requirements-trl.txt` | 199 | `aa6a4a19b1d81c22e6f1566a55f1574bb43f0fa12020756076177e7002b86043` |
| `dpo/requirements.txt` | 152 | `f4192c805bbefd20f901cdf4fc6861486b54d158fd2123551f60d7078a4c6c32` |
| `dpo/scripts/build_preference_pairs.py` | 26289 | `f66f6119ce214cb7748110ec003f34a1ad76eecad846dad67370fe1a144a020c` |
| `dpo/scripts/discover_badcases.py` | 8111 | `267ac8fcc829453f8908c46a5fa6dc0fb7a593ede09fb72625a7cd27b561e4de` |
| `dpo/scripts/preference_data.py` | 13359 | `91faac79cee9b6014b3cfd03dfdfad1474ca6fb25c592d7c56ae7540c6f01cdc` |
| `dpo/scripts/preference_rollout.py` | 11049 | `b91dc1b1972d5e0c2153ee3d21ea45685fbd37b9f4fd7026aa9b9de196f662fb` |
| `dpo/scripts/run_train_dpo_zero3.sh` | 9495 | `fc541efd60191b111e7b7d75def88b3537165d8a8092c3db187005ff5f4c8c5c` |
| `dpo/scripts/train_dpo.py` | 52790 | `93f4aa128bd5a60af36db6c25d79cdf7f01faee204e71ee9f63353960c675617` |

### environment

| path | bytes | sha256 |
|---|---:|---|
| `environment/README.md` | 2896 | `00a2ad90e614d42b1b065c0aec2fefabb1965cc963bdc59e4eac1e40ed488494` |
| `environment/RUNTIME_VERSIONS.md` | 522 | `e52951f548ed1f590b7bc391b07cc5243ae5a9a7708cbe69c5bac811cc4b2d97` |
| `environment/env.template.sh` | 3324 | `2dddb674bf8def5854b31fe04c9433424f281875653f82ec7ef5e4d5572c3e78` |
| `environment/requirements-core-observed.txt` | 388 | `e1b7c50395c6326deea04daefea70257a19370235c477559952f425ea96c4338` |
| `environment/retriever_pip_freeze.txt` | 3728 | `f077f160bb383b3dda5ebcdaf2526b511a6b0ee0612ca6510f9660cd7a5cd397` |
| `environment/rl_pip_freeze.txt` | 4385 | `2ec3728256325ed4723e0f2948888192bacc6cc140fe03c4a4b4e15453788fc8` |

### recipes

| path | bytes | sha256 |
|---|---:|---|
| `recipes/rl/README.md` | 5922 | `2398d99b3999b9368c12985bd4b57e516082f2780cb2f82785121cc1387ccdb1` |
| `recipes/rl/train_4x48gb.yaml` | 1973 | `1c0246aeaabf5addad11dd9b80ba14b4f65853b130682c1c5317310a3c3b8b2c` |
| `recipes/rl/train_5x48gb.yaml` | 1037 | `ba206047aa11108a0203c121afbcd0862d1eb8250d2f2acd878885d50f024047` |

### repo_root

| path | bytes | sha256 |
|---|---:|---|
| `.gitattributes` | 220 | `3a62a151b7887ee92f18a8813b4dd7257ae8864d820910233fce1d6b799b6a88` |
| `.gitignore` | 764 | `23f24c773b78c7ccefb93423edc7f8374d23748292bf984ad16cfaeffe70e499` |
| `pyproject.toml` | 699 | `9d56ccd76f2c5b6ec4ea56022340c87fe070e3ed9ba02801ed2ec9df48efb9cd` |

### runtime_assets

| path | bytes | sha256 |
|---|---:|---|
| `runtime_assets/retriever/README.md` | 2455 | `79dfd2ffe94f97bbb02d95522d1dcbc0634b8b2a2f134f6167b182fb0ce46459` |
| `runtime_assets/retriever/hybrid_retrieval_server.py` | 29792 | `982556cd88e773e44646e63c5a75b63b9f14536efd5799cb0224e0dd51d0e7f7` |
| `runtime_assets/retriever/retriever.yaml` | 725 | `151c3d85d30ca52b68a98b74ae86f5bbf99dc9c16c48e71b7474e40584190c22` |
| `runtime_assets/retriever/retriever_rrf_v1.yaml` | 740 | `480266016ed3cda3cb6f3f4e6ccb918b38a6c70ccd66e4f24b3c1e896a970651` |

### scripts

| path | bytes | sha256 |
|---|---:|---|
| `scripts/README.md` | 2058 | `4ee9a11b4fc16e13cab2390e2569f325de12c24e7359bb444baebbefcbc7dd48` |
| `scripts/_run_runtime_job.sh` | 6680 | `e2992460e9231587935ab3ebb4401fe57f83f94749ad739b5100361342930107` |
| `scripts/async_eval_worker.sh` | 1016 | `aeec7cb7da9fd8a9289560e911e01acaac8b1830521c949ac518a5a4e326d6e1` |
| `scripts/bootstrap_env.sh` | 947 | `d1e17970e9ed9746625d67d207115e99ecce8281cfdbc905d82ccfaf9bc07376` |
| `scripts/build_code_inventory.py` | 3069 | `fbb2658bbddbc8191975156ce5253ac1985f92539a719412f90631f1c8343a1d` |
| `scripts/launch_retriever.sh` | 2426 | `2097a9740c0b25a087e89230c1c5b97d8be1a0122235d59f8bb79eb2621f680e` |
| `scripts/preflight_mica_formal.py` | 9842 | `a6ea4f5ffe72db884b1b362d571cb95cbb3908e9f5b20dca896b096978a78b97` |
| `scripts/prepare_verified_resume_recovery.py` | 13841 | `3a815e65163dfeb8ab6525806720118c5ea26f378e4d12a0dac979211917063c` |
| `scripts/resolve_mica_formal_config.py` | 2250 | `537457b617ddc0d1a2f40aaf814b7f46a4cdbcf7a6fed7b7ea31c84e7fd1173f` |
| `scripts/resume_rl.sh` | 176 | `6bb3b7b6f3f15167222d0aff0bb73efeb45e32dcc04ef21631ea549e145067ab` |
| `scripts/resume_verified_formal_checkpoint.sh` | 8449 | `99dadb67a296e7e33799d238cec1dd8b14745ba4b967797434a012fe16fd61d9` |
| `scripts/runtime_guard.py` | 5467 | `36ee203cf22ecb33b8560b268f9add0a475981b7dc01117bf8f2c019bf85b529` |
| `scripts/test_code.sh` | 680 | `755f7abd8560e8567685722fbb3d9e98045e6e27f8ae43bbfbff1b38df2a4e4f` |
| `scripts/train_rl.sh` | 2518 | `37b2920c47ad9e4d83f55de1aad92961f855552a18e205316ebad1a0245d0e30` |
| `scripts/validate_48cpu_resource_profile.py` | 4712 | `73d6f24edab2f69498106642a8658e7f8c781b9eb360e205fc36598aa3369f59` |
| `scripts/validate_readme.py` | 8357 | `f5aeb20234240b6f939ca1b680ff5b1fccb42fa02b91a4ac9efc58351ef4417e` |
| `scripts/validate_static.sh` | 1622 | `8a23b310a611d04a2d4bfcde00f7980a64d1da3f2b591e8a0d52e72259c0eddb` |
| `scripts/verify_checkpoint_readonly.py` | 2659 | `c8af6683b6f6e09e96fa91c16cf679706b4673d947e5437428239d542e6ad9d2` |

### sft

| path | bytes | sha256 |
|---|---:|---|
| `sft/ATTRIBUTION.md` | 3643 | `1f690b238f77cc3ff112a8bb8404a5fe5806d20128d9214d40743857299fc038` |
| `sft/README.md` | 17385 | `47e733622daa9881233a25107839bb8d73e97fb70f1c155ae6c4431044d6d57e` |
| `sft/checksums.sha256` | 424 | `fcce333a613029fe49839ecbb6fec4da842443cbc563eaba9bd053054f8b3063` |
| `sft/configs/ds_zero3_bf16.json` | 569 | `41e04c1a169b122eb058f1018edba49648f8c1ebd8f732751c279e10d0d981f9` |
| `sft/data_generation/run_teacher_rollout.sh` | 1985 | `46fd37c2bee17318ee460a911fda5dcb6d69852ae96a7404b55c187b14a4c72c` |
| `sft/data_generation/search_sft_hybrid_v1/hybrid_retriever_v1.py` | 10023 | `48fa1f7369b1b6c1cc7cd959d5ea54df148100a67701b97e0c054702175a5791` |
| `sft/data_generation/search_sft_teacher/DATASET_PROVENANCE.md` | 3488 | `2628aa9f69a15361b7b98bdafaadcfe2b32f6912e5c9dea68c1412bd0e3e6567` |
| `sft/data_generation/search_sft_teacher/README.md` | 64705 | `da4d8aa333a8bb9240a07f313bc3f0b36abdf5b78a6e423e4be68e31132c4170` |
| `sft/data_generation/search_sft_teacher/answer_utils.py` | 4716 | `fd025c137fc60ba8567af789ef614d57ed51b0cd1e5b58c5b0a54b0bfb70302a` |
| `sft/data_generation/search_sft_teacher/batched_retriever.py` | 3807 | `9f1a39f62febac2f75638587c2f27611c46e487361582a8934913f7f454e80c9` |
| `sft/data_generation/search_sft_teacher/build_sft_2600_release.py` | 16660 | `2d3d677a8eee67941bfe097ad07cd5394a9fbb657bb9791b016b64ce95748db6` |
| `sft/data_generation/search_sft_teacher/controlled_rollout.py` | 30243 | `9ce6706398840d1c849f2aa25bf4200b6afbeb350de0ccbe9a46840f74187c82` |
| `sft/data_generation/search_sft_teacher/deepseek_client.py` | 26111 | `ff68456926c18ec0cbbd51cd0ee7645dbdf5c947df7a3b1fc1c1eac2e9946598` |
| `sft/data_generation/search_sft_teacher/deepseek_key.py` | 10183 | `91bd6add471f016647cb79f13fe706232196d637757817a511cabfd3c36f3a71` |
| `sft/data_generation/search_sft_teacher/deepseek_rollout.py` | 36228 | `29d89e391becbae28aeee04d10dd0cb6142cb3f4133c13139b22dc077d07044f` |
| `sft/data_generation/search_sft_teacher/generate_direct_answer_sft.py` | 32881 | `23fde5796a6a874128c239dc1cd39459df6da820b5d43a31ef4907f9932c8d49` |
| `sft/data_generation/search_sft_teacher/probe_chat_continuation.py` | 5555 | `b7564604eec4ded56bb3f9a7d30289e9de3b4766c3d10c159c9f13391bbf9d3c` |
| `sft/data_generation/search_sft_teacher/published_sft_format.py` | 4457 | `71475b3d6c918ddab35210f9a0370f1044d82e32ce3de483013db1a9be42f95d` |
| `sft/data_generation/search_sft_teacher/replay_api_responses.py` | 7402 | `198559df30674a571fbb3894c43ffe2482916767c642c593e43649111d529bf1` |
| `sft/data_generation/search_sft_teacher/requirements_direct_answer.txt` | 48 | `0d9e4b5be3f09851fe111343e3daea45e7fec9ce0723a8084a8457a4b71a7b6d` |
| `sft/data_generation/search_sft_teacher/test_api_20_questions.py` | 15586 | `e84a7690243296e44805b8a8acb56903b8113631425c0da257371e44ac3e5120` |
| `sft/data_generation/search_sft_teacher/test_api_question_selection.py` | 4566 | `e8adfb04aac2dbe2e88e3ce43390eaba680facfa837ab1e8468a3ecdbcec3d90` |
| `sft/data_generation/search_sft_teacher/test_batched_retriever.py` | 4645 | `b6b5a346c6226b9491ef856d001d993d3086525c7c5fedf76894f52cf8e9443a` |
| `sft/data_generation/search_sft_teacher/test_chat_continuation.py` | 11692 | `63f96c89e5eb3334876a193e2e1f5ac6451c9d7b5dcf0a6c7639b856f05e75c3` |
| `sft/data_generation/search_sft_teacher/test_controlled_rollout.py` | 5946 | `d2087ac7d2b99d91c93a8d6ee46c7b9985e73db9d2aae732d15574d232dba191` |
| `sft/data_generation/search_sft_teacher/test_deepseek_key.py` | 7192 | `d053101f7c93b50fd520d43930366bbdf7e1eb9b572996b6eb361e223f7956fc` |
| `sft/data_generation/search_sft_teacher/test_deepseek_rollout.py` | 54915 | `8fe406c51275f1fa85250b854c241306513f1ffbcebb7500e474975f8c82d518` |
| `sft/data_generation/search_sft_teacher/test_direct_answer_generation.py` | 3229 | `aa87af9383c18fbf936b9d4091c77dc3b1af34629d66feb1026588579186c3c6` |
| `sft/data_generation/search_sft_teacher/test_final_protocol.py` | 8886 | `6e2e83bd6a5e0ef759e0d015aab53baf7e334aed69346cdf8cc5eb299433cc35` |
| `sft/data_generation/search_sft_teacher/test_max_thinking.py` | 2188 | `ad948ca000cc6b0cb8e7b84b570715d518585ad5ef4492c787ed9e874bfd0e61` |
| `sft/data_generation/search_sft_teacher/test_multiturn_context_api.py` | 33250 | `25842bb9991838f235eda81c26f7e4322236e4e7133ca64ee73604f35df939d1` |
| `sft/data_generation/search_sft_teacher/test_multiturn_context_selection.py` | 12669 | `2a4f663e76c8fd2424a7e77899f3ee0c367576aa73259bb8fbc30d0d83488e9e` |
| `sft/data_generation/search_sft_teacher/test_published_sft_format.py` | 10416 | `fd1b8ec4472b7088def0a8abe703c6bff5a18ad2413bd3d8831b99ab0f6c7d28` |
| `sft/data_generation/search_sft_teacher/test_search_extraction.py` | 13082 | `1426bfe541272073674da037eb842ddd5a2ef140758a4a9dbc25548edee4645d` |
| `sft/data_generation/search_sft_teacher/test_search_protocol.py` | 29868 | `56c19a991fa813831f4876be7893e8a1bfd4f6c82bf861ef571cf63e47241f2e` |
| `sft/data_generation/search_sft_teacher/test_short_answers.py` | 9317 | `3709e9d4e646f2147b708713e056f808c5c70e529cc62cc174cf53559fa38418` |
| `sft/data_generation/search_sft_teacher/test_token_budget.py` | 6633 | `94712f8f708797a63864095921b4e713206d2c7ef3104126e33769cba3297650` |
| `sft/data_generation/search_sft_teacher/test_tool_boundaries.py` | 12754 | `2bddd4edbad59f94bd94c851ddd8f53b925579d626c212ae8148b8d698cf5b65` |
| `sft/data_generation/search_sft_teacher/token_budget.py` | 5385 | `5fc01417e49211133c9d8980f6a7486a9a5e84f80d49ae189f34a5c5cf572396` |
| `sft/data_generation/search_sft_teacher/validate_direct_answer_sft.py` | 4434 | `4a777cf1c2db4ccdd5e66664b174921c0c041f8a50ccf027c78e4267351e5407` |
| `sft/data_generation/search_sft_teacher/validate_teacher_rollout.py` | 29675 | `8989d62dfccce851259f20d7e3ba56d0b70696bd3aa99e00c9874297ccab041f` |
| `sft/dataset_manifest.json` | 2865 | `f76d0ada754bbd4056a67c196adebbf34fd46b9d2cc4f45ee1df1bd64d6d438b` |
| `sft/requirements.txt` | 152 | `f4192c805bbefd20f901cdf4fc6861486b54d158fd2123551f60d7078a4c6c32` |
| `sft/scripts/run_train_sft_2600_zero3.sh` | 8303 | `848a117ec64302ee427462f2299bb4ba336bcce24bb20e3c4c96a1c1634135a9` |
| `sft/scripts/train_sft_2600.py` | 42657 | `96872540c064128a6fa67076e17dda9692a3dd1f23f402862b14bffd9d7e7cc8` |

### src

| path | bytes | sha256 |
|---|---:|---|
| `src/agentic_rl/README.md` | 1378 | `5384f230d0653f036f2194058edcf46b7472b2b97927b9c0f220992209ae5996` |
| `src/agentic_rl/__init__.py` | 78 | `5e9dabeb9b9ec3e1a11cb68b13b73f1f11d514a3dbda94ef7d0a835095371737` |
| `src/agentic_rl/advantage/__init__.py` | 1964 | `2e38f447a0511bc1bbebafa49f994eba2e814bc921aedc55ccf113d5ab23295b` |
| `src/agentic_rl/advantage/a2tgpo.py` | 73553 | `9661bc01f9fe2cf65035c6cc12de994e8a5f898684775bf516e2dbad2d5ff1be` |
| `src/agentic_rl/advantage/mica_ig.py` | 15595 | `da2c3fe48716ede2355368136b7a995e9c97d50ac8b63ab6aa7bec813a460cb5` |
| `src/agentic_rl/advantage/role_localized_gate.py` | 14335 | `4faa97b10be764a94b118a9948a65918f47b9fa860d2a902180f9f7825f7146b` |
| `src/agentic_rl/advantage/stop_continue.py` | 15470 | `a9d281ce55bde5357ebbd8b1965df85c857cbec07ca4ca4f78f7b66655bf5902` |
| `src/agentic_rl/assets.py` | 4733 | `1256a791f83f4b46c600a977bbcf58ade43e9129e5ccce08095bc9e9507653d7` |
| `src/agentic_rl/checkpoint/__init__.py` | 277 | `1de6ba58c69f24283360d5b26175b2c166192462ef8c051c677684cab893e0de` |
| `src/agentic_rl/checkpoint/atomic_commit.py` | 8441 | `68e487e5f7a0ec53f74f26a052d3bfc480755ea38872a06d73d9f8cde582f466` |
| `src/agentic_rl/checkpoint/fsdp2_dcp.py` | 2494 | `48cd9009ab11f3a6a202c3bcd16a9aa128650f577af3a3174cf6a8a0bd4fb5a7` |
| `src/agentic_rl/checkpoint/state_schema.py` | 2307 | `8d0660762daf08cdb1ea14a7077215d86abb1456f335ac2396bb6ea2b47a2303` |
| `src/agentic_rl/config.py` | 60188 | `f433ea6f65442b5dba2e8865e683181cd3a6e16c8eb93008d06cd24fede183dd` |
| `src/agentic_rl/controller/__init__.py` | 360 | `e90831d047994fb4bf3b7231d1451b92576b71da06b0bc82cb534cc3655485d6` |
| `src/agentic_rl/controller/attempt_state.py` | 2233 | `1da533ef6c2eb4c62a1a40dc971d66060d30db0a7a39ac1f1d0580ee51db6da7` |
| `src/agentic_rl/controller/dataset_view.py` | 7776 | `cb127681e3f3e53274c10bbfc199cde7818d2568bb15d5f34955b1401e6225d4` |
| `src/agentic_rl/controller/prompt_sampler.py` | 2845 | `d3723b8b915ac12f255889b3ec0057ec0767fd37d6a31671a79d47ccae0760e2` |
| `src/agentic_rl/controller/snapshot.py` | 3310 | `7e5151a6fc237fcca3c6b320aa43b95d372f63a345ad6954346c28cd3a1af29d` |
| `src/agentic_rl/controller/transaction.py` | 9977 | `7a5fac6428898c31895f8228566faab799da9f75ea53a1ae5dc5a270e9f6c5eb` |
| `src/agentic_rl/controller/update_controller.py` | 16214 | `dbe1733fd424a8790ae97974fb7911f2376f45cf5ad4a9700aa420f6a73b60ef` |
| `src/agentic_rl/exact_ig/__init__.py` | 1063 | `d9b16f3dd9078b2b659cf517954f99f8650b3d4364836853aeec67344e22fbb2` |
| `src/agentic_rl/exact_ig/alias_reduce.py` | 792 | `c1cddef20c970a89adebc5b437b87a525bfe2864477cf7fde8a05f9dfd2ce376` |
| `src/agentic_rl/exact_ig/fsdp_scoring_window.py` | 6718 | `c799d427b28bec90b75781e2092d738f50d80780ebb734996b90d90fe8f75b47` |
| `src/agentic_rl/exact_ig/masks.py` | 2323 | `2253e0818c5f0e808d0d9aaedd75b6ba1fa23e1f14e942fbdf32826c8e474660` |
| `src/agentic_rl/exact_ig/position_ids.py` | 1839 | `d10286645870a3991340e93826380cf52a7d54b3a374fb510396e77aceccb0ad` |
| `src/agentic_rl/exact_ig/precision_policy.py` | 8506 | `8ca382c11930527915d51fb3c6bfe3b5b01f7928b6d71b80bec3bbdff8b453f9` |
| `src/agentic_rl/exact_ig/sequential_oracle.py` | 14057 | `77e870b5f85d3ac9f4a20d51018f1e534b97ee79a65b8d257406acf456c07b29` |
| `src/agentic_rl/exact_ig/target_schema.py` | 15883 | `3ccc60b9ec7c120279dd4f828a66bf67de808c23bd82e466d6c59b04c032255f` |
| `src/agentic_rl/exact_ig/task_builder.py` | 24189 | `45d75f6fe2034170c1ac2cb160285a3787d207c819e78fb72bf3cddc3df17341` |
| `src/agentic_rl/exact_ig/vectorized_scorer.py` | 46524 | `1954d11b8e997702f2eac6f197cf4f9ee44d035c66dd902876d453d199d379de` |
| `src/agentic_rl/metrics/__init__.py` | 230 | `cac923cb267bb414453b20ebd5c7a894d045043b6ded27dbf7a55af1710d2473` |
| `src/agentic_rl/metrics/reasoning_collapse.py` | 1974 | `2d99606ff578c90c7e61a1dacda9581beec1ff11b4696bcfdd3557d5d1aab31f` |
| `src/agentic_rl/metrics/runtime_records.py` | 37836 | `bb6214bd55b66ab05616779964a57bda52798010c79458ae799fc815f22ae636` |
| `src/agentic_rl/metrics/schema.py` | 5483 | `c83bc12de48616633cd03067e3b3b2f155ca5fd80d0bdc6ed5e3f1df022b6fb9` |
| `src/agentic_rl/metrics/sinks.py` | 1651 | `245be3b3c9e9524cfdd606d39f4c602745c1e30fcc9f424194d7341410edb9b7` |
| `src/agentic_rl/outcome/__init__.py` | 609 | `bfe824e889021cb018aa105c44ed0fd0ec0b1584bfa9cfb123d3e352fe174b99` |
| `src/agentic_rl/outcome/format_indicator.py` | 504 | `896e32e5598a5d6da8cadff84c011ac5ff9df7ca577715b7b2243867e709c4fa` |
| `src/agentic_rl/outcome/parser.py` | 6456 | `8cf32c38c147728e4a1da0059cd53d04cd3178cbbf29301823e4b1f1b9fa320b` |
| `src/agentic_rl/outcome/token_f1.py` | 4635 | `f9d251dd402607091fd606cbfdf9a2c0abd6d42fd368549eac8e33800cf9f54a` |
| `src/agentic_rl/outcome/workers.py` | 3976 | `a82df1f0bf2a96e865ec4612949690fc1fa996f8532235890521691542530bc8` |
| `src/agentic_rl/policy/__init__.py` | 236 | `f12721ebe1ad5bb903bc4ba42fa5a106127d4f3640807fb3b9a13e3723a62eb1` |
| `src/agentic_rl/policy/gate_gradient_calibration.py` | 12837 | `93fb5569ff7e6257de767559ea81a2493f5158bf5690182cfadc952d724ecd7c` |
| `src/agentic_rl/policy/reduction.py` | 3178 | `d8b373907e9cf638cfc8205e6eb8fe909588b9fbc9b0abdf9263402990a11a77` |
| `src/agentic_rl/policy/reference_kl.py` | 6835 | `d2353c5217ee27fb08357cb8f294201344974f64b52194bd21c90506500bc4e3` |
| `src/agentic_rl/policy/strict_onpolicy_loss.py` | 9712 | `b2b45c0c6c57d8c9fc609e7259223456a35a60de0cd0e7d0baacad0c440e7634` |
| `src/agentic_rl/policy/turn_ratio.py` | 1737 | `1e1c54e3931d2a19afe706f29c508a995fd455a46002bcfdcf054e97242a8e34` |
| `src/agentic_rl/qualification.py` | 5915 | `b6f36c029d917f488423e3bae8763112f24fcd6431a10e1a555f830a88093cd7` |
| `src/agentic_rl/retriever/__init__.py` | 403 | `6204c8b285e230615df23d837d37055a9996a3d5ce7ec26675056ebd355687ec` |
| `src/agentic_rl/retriever/client.py` | 10906 | `87a93ca77f2638eb2a6c0a9df57d07e0e1e1c276d51c0c9804e96672c00ea850` |
| `src/agentic_rl/retriever/health.py` | 2204 | `20cd8e0535ce06cbdc67ccdd88a4438387c4bcfc71379d2dd38e402662c4f905` |
| `src/agentic_rl/retriever/policy.py` | 1054 | `45a92ad070b78ffacb5c6643ab9113f11549948b9cb64736da8cfc55ec5f66c7` |
| `src/agentic_rl/retriever/protocol.py` | 2217 | `a40b69bf81123239ef464ba709cd24eb800d53e70df00137c4022b493009ed98` |
| `src/agentic_rl/rollout/__init__.py` | 320 | `93f69bb07acb4304152798e0a6555ef46c2d8cafb9a058c0a70574dba3a0b8b8` |
| `src/agentic_rl/rollout/agent_loop.py` | 3093 | `6eea80d1f931d07159e7d24d83848b6561de4041a1458ade4a7b7bcbf0e06631` |
| `src/agentic_rl/rollout/search_role_provenance.py` | 19574 | `ce811c665b914a57ce308e16ad311681c7c35daa13c1456329e56dbdd497ef7b` |
| `src/agentic_rl/rollout/token_provenance.py` | 3381 | `7b253a5881c9a0beb1343598d5e94f4a5bdedf63c2679e3993414f4bddb826b1` |
| `src/agentic_rl/rollout/trajectory_schema.py` | 25751 | `885677df7d0ac2e7b0341594f23b9baccb55a12204425f6e0ccd745ff61e34c3` |
| `src/agentic_rl/rollout/vllm_manager.py` | 2624 | `497a365e83eae4ffb48319db313da983ccd7c1e72d918238c6927f001f230ee9` |
| `src/agentic_rl/runtime/__init__.py` | 725 | `831726e72cf248b236926bddd60917d4302927f6bf42a06fe1b1fd3be017d7bf` |
| `src/agentic_rl/runtime/async_eval_worker.py` | 19809 | `2def30522f04b4bee7dc18821cc392e52dd39e1959cc4ebfa70cb5e2e4a2b546` |
| `src/agentic_rl/runtime/capped_vllm.py` | 29582 | `07d33a34c5dea7725216cc1fb660e26a7cf6c594d7fa7a4c269d3d216d4cfee2` |
| `src/agentic_rl/runtime/entrypoint.py` | 491 | `b89c28df1a5f9ac848cb3b77487efe614d680b1f908a5ffc6d0bc4b0347bb68d` |
| `src/agentic_rl/runtime/environment.py` | 3411 | `0d2fe6945210566e6518261f5d2aa2934796e464fd37f2545ffbf35d3e681d15` |
| `src/agentic_rl/runtime/fixed_eval.py` | 8457 | `38de064da6592d051d3ae368b2088c97ad617f0599e2819a60db8f51f68343bd` |
| `src/agentic_rl/runtime/formal_state.py` | 6516 | `0b3ed21fff94fa9274074eb3097ebfe80116213b518d049533d32728f7368c37` |
| `src/agentic_rl/runtime/fsdp_worker.py` | 139955 | `7ff429ca5bd6de9ecd612e9770906d96200b0c327559b1e47ba00a3794b06778` |
| `src/agentic_rl/runtime/learner_batch.py` | 26924 | `d4a3ff4bc5ed5dded1d7f5f2b4419982b78a39268142dda575c18c57a960a0e9` |
| `src/agentic_rl/runtime/postprocess.py` | 11336 | `d7eaece236a674e227290fe93967968ab041fa532d64543bf46f4e8338d888b8` |
| `src/agentic_rl/runtime/pretrain_controls.py` | 3292 | `4e61e6cf5478035e32891b57304350ec8cb16ba54f1dec20bfb9bca33e56c17b` |
| `src/agentic_rl/runtime/ray_topology.py` | 17310 | `f676823118f311545b9a70a09b8523b150a6ba2a77512dd35070ff509e0aa435` |
| `src/agentic_rl/runtime/resource_guard.py` | 16734 | `7945c329f6ac1e7c007140e0773cc6d0570f49d066e8ed708b59b5f663052bab` |
| `src/agentic_rl/runtime/resource_plan.py` | 9388 | `8d8fda728a4b37bf71aeb4acf986aec0d6e350b0a35d58ae6ca8289155f6c1c8` |
| `src/agentic_rl/runtime/retriever_command.py` | 2988 | `ab68f06fd801538de6644d281044560a259d81e259322361a65746daffdb3b60` |
| `src/agentic_rl/runtime/search_agent_loop.py` | 31982 | `231fce4e80cea00686587e53dff2695f9979d3adb159faa3827a61f38478aa47` |
| `src/agentic_rl/runtime/stop_branching.py` | 57123 | `dbc79ac154d6882b2328001a4f02d50182f56ca1f676776712331b0bc889591b` |
| `src/agentic_rl/runtime/verl_config.py` | 19080 | `f6106ad4fe6797c53748e1f179267230e47f14645151da49e10d11584c37163f` |
| `src/agentic_rl/runtime/verl_runtime_adapter.py` | 315851 | `f2beb4c9bcecf1db314253ed2e44ea748f06ee47d5c1e7b558d020f9207b3f57` |
| `src/agentic_rl/selection/__init__.py` | 931 | `bdb9c618bd263a4ffc39a2da3f8f176ccb422c0319731cbd375caafed94165c9` |
| `src/agentic_rl/selection/candidate_pool.py` | 15734 | `c88b723b6c14fa538989017d613961231ef9d9d75d214fd6674211c3b2aab192` |
| `src/agentic_rl/selection/channel_scale.py` | 6344 | `b869bc5b269be447465e9c8a12532593bdfee45280b77d5a091dc58d450a2991` |
| `src/agentic_rl/selection/health_gate.py` | 1158 | `768ea639bee3163340a4730a913de61a343971e57912e471b33d414cba1a7649` |
| `src/agentic_rl/selection/paper_ragen2.py` | 1235 | `b61a658f62d3da244078f68b0af61df9a6fee2838ccd8450c4ca7bcdfd5e5b1e` |
| `src/agentic_rl/selection/prompt_variance.py` | 4169 | `e0709b1e969af3ee72478e1234ef886f4099f856a4a917da246c94b057cb9b2d` |
| `src/agentic_rl/selection/top_p.py` | 1782 | `65cf55c3d9c616ed87fa8f64a62d0c3cae67d0e005d806aed2127ad96ca8a6b6` |
| `src/agentic_rl/topology.py` | 15857 | `ebed408fd20fcb22fd7d61298ad92dba81b3cedda627102d4641f6551b957492` |
| `src/agentic_rl/workers/__init__.py` | 174 | `adda67db60b379cb6126fd0620076545ae5f715a5c3011b08c32054a5a28536c` |
| `src/agentic_rl/workers/failure_coordinator.py` | 1105 | `df7bfd662936632e54c4576866c2902ec3a6f1f2623922315f77d02aff5c03f6` |
| `src/agentic_rl/workers/fsdp2_engine.py` | 1718 | `bc66ff3a9bc1c4e5db18f6c8a7ac47683fe16e98b5963d98ef7839b5069dd5d6` |
| `src/agentic_rl/workers/ray_actors.py` | 15299 | `c7991b5d9df503199cedd4a3a12cbc142a5ed89da79d3aefd6c6bac6ec36f97a` |
| `src/agentic_rl/workers/resource_plan.py` | 1622 | `63e41d08841c1ac6b9a530c6e58df87bf1e847b4495f1ff271b92ac089b063e1` |

### tests

| path | bytes | sha256 |
|---|---:|---|
| `tests/README.md` | 988 | `0542e9d452605486497eb6255397b11b532450bf9470557441b0d03effb3750d` |
| `tests/config_support.py` | 1085 | `3c6bd1ca35c18be6d305fb79a429d8883f107c41e74bb3a7370a3c0c80764464` |
| `tests/fixtures/base_5x48gb.yaml` | 1173 | `89ccf62112714738d2ea6924053e9c4580242379fc3de9baa54801b832fc845a` |
| `tests/fixtures/formal_resume_u20_3rank_4x48gb.yaml` | 236 | `1c77111b8ceaf5d4a1c21fec749153c89e355ed816b4abb9f562ccd889c0e8bc` |
| `tests/fixtures/formal_resume_u20_to_u500_5x48gb.yaml` | 262 | `d86babc55847a53a3a72eb8275ade30b623490e241f679c8b52a03f151ad04d5` |
| `tests/fixtures/formal_train_5x48gb.yaml` | 303 | `8ad9660b8f28c90cc5fff5c7c1193c94e4a400d75e5e39ac46ca5aa6a6ede813` |
| `tests/fixtures/formal_train_5x48gb_base.yaml` | 154 | `e7926c4c3bf89c82db115a26ce2a78b498059527f930a9cd6714ae9ca9e17266` |
| `tests/fixtures/formal_train_mica_4x48gb.yaml` | 310 | `0245b4e653608f9c8a705f74273d8b806ec5e9871cef415e950cff319ac65255` |
| `tests/fixtures/formal_train_paper_mica_4x48gb.yaml` | 257 | `76340ccd88fe1c512a15ed6c33465ed0dc44c7f9975d9eb50aa430f136ca0910` |
| `tests/fixtures/pilot_20_5x48gb.yaml` | 236 | `9612e025af31616e6a6f54e8fa54d63b7621a006326e3c9ba5400cd4e224ffa0` |
| `tests/fixtures/reference_4x48gb_resolved.yaml` | 17416 | `ad607b59809c0125027f06cbb817ee36beec190ce12602b6cf455835194620bc` |
| `tests/gpu_test_guard.py` | 381 | `89e7b1d626f48868ef99e49382835c797cb2ddc3125b8daa3b7e2fa4ea85d700` |
| `tests/support/exact_ig_fast_path_audit.py` | 81283 | `f9954f9b143274cc2eb7c2b8dda891227ae3628db5da5be33b51ae21f4ede419` |
| `tests/test_48cpu_resource_profile.py` | 2770 | `8d0a14001ecd72fbc8842c713e929d8ff872282d6eedee6ef371d42376f52fc4` |
| `tests/test_a2tgpo_advantage.py` | 9401 | `67a2451d0c70e53ebf75c740506ace0649f96dca19ff5c266991a50347ec149f` |
| `tests/test_answer_only_ragen2_mica_integration.py` | 16416 | `d0bee5fa1b0a01a6fda21c216e2202f18d2cd48d1faba45fedfca61e8bd81dcb` |
| `tests/test_async_retriever_client.py` | 3026 | `319456e20f6b7764dc1094f81ad2938f042614a08e91061d83f12562b0831031` |
| `tests/test_config_schema.py` | 8095 | `bc07855bf0e8298bdd7a68b139e015e700d01737d1204d6485e6fbfa6aeff359` |
| `tests/test_dataset_view.py` | 1600 | `66a57c987800e61425d5eb30452b0baaa118f42a7925b55eeb0430d434051d54` |
| `tests/test_dpo_data_construction.py` | 18066 | `d78ad5312be92463eb40c08484e805309e588b3cdddda64c0b85fd50fbaeeac5` |
| `tests/test_dpo_trainer.py` | 13670 | `f6fbc9e2daf514fa517d583ebbd971cfc8c34de719377648919ede28ffb7c771` |
| `tests/test_dynamic_learner_batching.py` | 20709 | `3f6ea5a4f78321b6e968f66c727bd5e82b7f689737c45d3c60675927c948decd` |
| `tests/test_exact_ig_fast_path_independent_contract.py` | 9906 | `436a8011119e49cad3257185519975de4cfd93d66996611eef05e8fdd9fc40e8` |
| `tests/test_exact_ig_precision.py` | 7748 | `7fdda12f1cbf3e4eeef38a4f0434ecf7552beb7f5e217a51097cb7b7a89fbc34` |
| `tests/test_exact_ig_state_targets.py` | 9126 | `77c302748bdf62f70b25d3aa5906cd50fa9ac2a961cd3b4a1224b06e328ff845` |
| `tests/test_exact_ig_structure.py` | 17048 | `08d6dc513dac4d433bc4263a6ecc41809c99a0b13763a79edc643e35d048bda5` |
| `tests/test_exact_ig_v4_fp32.py` | 10101 | `031a22082c511526f83a9a3e23a8c4963d6c3c8f23906b37f674981b3301cff6` |
| `tests/test_final_asearch_production_contract.py` | 9241 | `9c4cffb34e550e89542d87789cd81f2eac19d567e4cd7b0afe6a6b70844d2fd2` |
| `tests/test_final_pretrain_controls.py` | 3716 | `1ce7002fb5cc07eb91e3c3ccb1f38dd45b9ab5cf85f82304c7e8e330ce465414` |
| `tests/test_fixed_eval_full_manifest.py` | 6230 | `d35716d78b9deaf72183901c0a659b10b97ad3346ddb2eb9f06418cca8a80ff7` |
| `tests/test_formal_resume_runtime.py` | 13271 | `f2d445bc1846457b77356b349c7ae7f83132a6a6c0479e9eaf08bf92545f8774` |
| `tests/test_format_advantage.py` | 4810 | `efaff86d140521e142b2c003022d9ca7c16940692099f1415ae496fb00822c06` |
| `tests/test_fresh_formal_sc_launch.py` | 4742 | `8b8037fc4834a0503d3878b23235048a8affab34af4b06df7fc8323e2c75cf3e` |
| `tests/test_fused_k3_learner.py` | 15667 | `7d6fdf3293a5916747cd21170c3846561eda308b9903f174716a750ad38d7489` |
| `tests/test_igpo_f1_parity.py` | 1651 | `d2abb6cd8637921af94e1529d8dcf3c9607abb4d6777c0453a17c5d46f53f4fa` |
| `tests/test_learner_optimizer_offload.py` | 7774 | `bcd8b9ca45f87c28540913e24c586d3fb30101f18b5195925a6ba2e0748d287d` |
| `tests/test_mica_ig_v1.py` | 10622 | `66a9f40d6b553fa438955808a5ec409a4d60c09f338733d537cb1f3aec3f37ce` |
| `tests/test_paper_ragen2_selection.py` | 8900 | `de98063db38fb676b8ebfa4329728d6d47915c118491600ad86593060314b804` |
| `tests/test_policy_reduction_and_kl.py` | 8340 | `1b3a69cacb4b08ccdbbe3dfd391b884381fa73524a351756f4290c08a45a2380` |
| `tests/test_prompt_sampler.py` | 450 | `06abb7b2a7f0d1d9e0050a319fb4e59f64dff2d6283c1a99f58b8511e53a3341` |
| `tests/test_public_config.py` | 828 | `69ca8c8dee34a3dbd9e3fa98ed5fb747c6a8f2a7b91ec565af36760b7fa7e381` |
| `tests/test_resource_guard.py` | 8427 | `89e1f75c2fb40455e09cfdfa3363ed153ae667812033a7714e8873d58fd024dd` |
| `tests/test_role_localized_gate.py` | 32392 | `1be5b1aa5a247bff44348bf7735c2b5bc4646abc4af49291466b81837d106e28` |
| `tests/test_rrf_retriever.py` | 11849 | `a140a87104551184494b647abb4da02133c4653a4640f1d21cfef6d5e8d90b47` |
| `tests/test_runtime_adapter_static.py` | 15824 | `4dba92615f0c955649c9f96df88b43246b9b35dcc0386c5a0166b9f60b4061ed` |
| `tests/test_runtime_learner_batch.py` | 2029 | `bd5294eb8ec58176458d1e92a5c1f8ae59fc86b0f641e0b51fd7f9b447f101e6` |
| `tests/test_runtime_ownership.py` | 29339 | `f6b896180c89cea98ac06c98853326074ede12877fd77a6eed896f112659af15` |
| `tests/test_runtime_preflight.py` | 548 | `83310072bbc1bea7a44e49ad6bb26fceacae1674b8de2e9c9a72ae7f2de71050` |
| `tests/test_scale_update_stages.py` | 7459 | `c62032232800cdc6c6ec98b7b9c21ebb93a147facc73e5d3d1e629fb37ec8da6` |
| `tests/test_selection_boundaries.py` | 3891 | `dcb74be9d0c099e3d0591d0b36cc9958dffd4a81b8df278da46224a9e1289098` |
| `tests/test_selection_math.py` | 6788 | `6d0423fe27153d11388c746bb19b04bb121b8016d38e8223796163ffa53bd1b0` |
| `tests/test_sft_2600_trainer.py` | 8794 | `8177f86e6b3d9fc8853dc9f0c93e6324ef0c944432bb1e650e2ea0d738da704a` |
| `tests/test_snapshot_checkpoint_contract.py` | 3789 | `c9cd0a265ef1abc6e7b56fbecf10533f3f416babedad426f2806d55861bc2143` |
| `tests/test_stop_branching.py` | 22763 | `6aeb327d4ba8e543f3043b851fefd752c7d48204cde357dbd88bbc16dcda8745` |
| `tests/test_stop_continue_advantage.py` | 13167 | `d01f9bc5e075dc558c4aeeaee6adec516ec438d652d4e5614f68c0627c8f071e` |
| `tests/test_strict_one_step_contract.py` | 5673 | `da22561fa55041a9bb1a864254811740c3ff1309a8110bc4824e43a447c60111` |
| `tests/test_sufficiency_novelty_cumulative_probe_routed.py` | 16944 | `59e8ac0f37279d2b23ace5d77ca776def6a6db016a6fef074bbb831143e226f4` |
| `tests/test_sufficiency_novelty_local_ig.py` | 9272 | `e7ffeabeae8c69cf7d9a9e7bb04218789ba634b568e131360d58b6736282ce31` |
| `tests/test_token_provenance.py` | 6861 | `cb50c8b20251305b4de64ce3972718ea0bb0544c81fe7f18ad5ded0cbf6d5421` |
| `tests/test_topology_decoupling.py` | 19233 | `9fb7451704ace0a789a60628396e73975668172372e856ecc07f3ec5fd2868ac` |
| `tests/test_update_controller.py` | 8296 | `08a9ea06361ee35d50dfa82c1b69db7c12aefd9035e27ede0529f832ee820bcc` |
| `tests/test_validate_readme.py` | 1510 | `15492ea829657ae854480c52f3ed86e86a9b49b277833b379db8580e3e660d26` |

### third_party

| path | bytes | sha256 |
|---|---:|---|
| `third_party/README.md` | 776 | `ceddc84af12f44ef4df96c188b9c9403b7f9b6a2e59d435cf8138a61940dd9a1` |
| `third_party/igpo_official_64165e2741ed8801f977948c8128080ce87b4101/LICENSE` | 11357 | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| `third_party/igpo_official_64165e2741ed8801f977948c8128080ce87b4101/scrl/llm_agent/generation.py` | 54797 | `7019243992a3b70fe4d74d3fff6808cb3d7e25fa0b9ec461a4effa41681333b0` |
| `third_party/igpo_official_64165e2741ed8801f977948c8128080ce87b4101/scrl/llm_agent/prealigned_vectorized.py` | 23073 | `636edca70e84408a988bfb2ff6c7ea0747d3f2bdbc5591d0ad34e3813c963cc9` |
| `third_party/igpo_official_64165e2741ed8801f977948c8128080ce87b4101/scrl/llm_agent/vectorized_gt_logprob.py` | 36023 | `a00da4b594238baa9b2fef911fb5d0a418c5c258d5097559fff3fc6389689f9d` |
