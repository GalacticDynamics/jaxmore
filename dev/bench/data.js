window.BENCHMARK_DATA = {
  "lastUpdate": 1796842927140,
  "repoUrl": "https://github.com/GalacticDynamics/jaxmore",
  "entries": {
    "jaxmore Benchmarks": [
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "5f2db852f7961b0ecc474761b56a43cb3105790c",
          "message": "🧱 infra: set up unit, usage, and benchmark tests (#18)\n\nSigned-off-by: nstarman <nstarman@users.noreply.github.com>",
          "timestamp": "2026-04-06T13:51:59-04:00",
          "tree_id": "5542ec5ba7e2ad6b4db25a419558146915ac9d7b",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/5f2db852f7961b0ecc474761b56a43cb3105790c"
        },
        "date": 1775498092878,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 28.421862325560138,
            "unit": "iter/sec",
            "range": "stddev: 0.0015677496672958792",
            "extra": "mean: 35.18418281481462 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 103098.64306415794,
            "unit": "iter/sec",
            "range": "stddev: 0.000002020995515334754",
            "extra": "mean: 9.699448705427708 usec\nrounds: 28658"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2261.5436695870476,
            "unit": "iter/sec",
            "range": "stddev: 0.00003111084653058876",
            "extra": "mean: 442.1758524709796 usec\nrounds: 1376"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1760.8287851101222,
            "unit": "iter/sec",
            "range": "stddev: 0.000020995758596601017",
            "extra": "mean: 567.9143869387959 usec\nrounds: 1225"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1877.899960369682,
            "unit": "iter/sec",
            "range": "stddev: 0.000014494730917783398",
            "extra": "mean: 532.5097295401938 usec\nrounds: 1283"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "30acacfcbf6239d7a1ae3cf87e3f701b3e91c459",
          "message": "✨ feat: structured decorator (#13)\n\nSigned-off-by: nstarman <nstarman@users.noreply.github.com>",
          "timestamp": "2026-04-06T15:47:45-04:00",
          "tree_id": "120356403888c1f06c2871246a10c3950d703511",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/30acacfcbf6239d7a1ae3cf87e3f701b3e91c459"
        },
        "date": 1775505026010,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 28.661238774912093,
            "unit": "iter/sec",
            "range": "stddev: 0.0006539598453694073",
            "extra": "mean: 34.89032724137957 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 99081.30638928752,
            "unit": "iter/sec",
            "range": "stddev: 0.000002356215941072417",
            "extra": "mean: 10.092721184670594 usec\nrounds: 28700"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 119207.03437250502,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013409593678520966",
            "extra": "mean: 8.388766697065394 usec\nrounds: 50488"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 117143.59763887092,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013743093060539543",
            "extra": "mean: 8.536531403814228 usec\nrounds: 56076"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 112081.933488852,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013209818185795076",
            "extra": "mean: 8.9220445157601 usec\nrounds: 55149"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 234496.2586050915,
            "unit": "iter/sec",
            "range": "stddev: 8.499716040520067e-7",
            "extra": "mean: 4.264460362602508 usec\nrounds: 105065"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 110693.38657641734,
            "unit": "iter/sec",
            "range": "stddev: 0.000002689212429036965",
            "extra": "mean: 9.033963373319041 usec\nrounds: 60202"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 117728.04965366232,
            "unit": "iter/sec",
            "range": "stddev: 0.000001577879393932597",
            "extra": "mean: 8.494152438113472 usec\nrounds: 59165"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 80718.05412804072,
            "unit": "iter/sec",
            "range": "stddev: 0.0000014609160040975745",
            "extra": "mean: 12.388802118714716 usec\nrounds: 44461"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2099.39407277759,
            "unit": "iter/sec",
            "range": "stddev: 0.000032456510017905495",
            "extra": "mean: 476.32791430955905 usec\nrounds: 1202"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1827.1857938108894,
            "unit": "iter/sec",
            "range": "stddev: 0.000025612066717144997",
            "extra": "mean: 547.289719188512 usec\nrounds: 1282"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1937.5879600045514,
            "unit": "iter/sec",
            "range": "stddev: 0.000030493914231479554",
            "extra": "mean: 516.1056017284764 usec\nrounds: 1273"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49699333+dependabot[bot]@users.noreply.github.com",
            "name": "dependabot[bot]",
            "username": "dependabot[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b035f4ddf48016f973fce13083846fa160214d43",
          "message": "build(deps): bump urllib3 from 2.6.3 to 2.7.0 (#19)\n\nBumps [urllib3](https://github.com/urllib3/urllib3) from 2.6.3 to 2.7.0.\n- [Release notes](https://github.com/urllib3/urllib3/releases)\n- [Changelog](https://github.com/urllib3/urllib3/blob/main/CHANGES.rst)\n- [Commits](https://github.com/urllib3/urllib3/compare/2.6.3...2.7.0)\n\n---\nupdated-dependencies:\n- dependency-name: urllib3\n  dependency-version: 2.7.0\n  dependency-type: indirect\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>\nCo-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
          "timestamp": "2026-05-11T17:29:40-04:00",
          "tree_id": "998bd4c858b553856b25325ec4338b21f2514c7d",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/b035f4ddf48016f973fce13083846fa160214d43"
        },
        "date": 1778535155652,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 28.068052902890916,
            "unit": "iter/sec",
            "range": "stddev: 0.0004947738294519408",
            "extra": "mean: 35.62769399999967 msec\nrounds: 28"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 101859.02615625408,
            "unit": "iter/sec",
            "range": "stddev: 0.0000022822158520719765",
            "extra": "mean: 9.817490287664612 usec\nrounds: 28469"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 117732.20095283611,
            "unit": "iter/sec",
            "range": "stddev: 0.0000016803230185398095",
            "extra": "mean: 8.493852929842049 usec\nrounds: 48929"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 116215.45650846469,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013649709690092482",
            "extra": "mean: 8.604707411936758 usec\nrounds: 39113"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 112826.08713880085,
            "unit": "iter/sec",
            "range": "stddev: 0.0000014430657809415971",
            "extra": "mean: 8.86319844425501 usec\nrounds: 53093"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 229203.6208811714,
            "unit": "iter/sec",
            "range": "stddev: 9.473231065578967e-7",
            "extra": "mean: 4.362932819976876 usec\nrounds: 104406"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 120933.22811672158,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012849177558122128",
            "extra": "mean: 8.269025937477052 usec\nrounds: 58371"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 117443.95354283234,
            "unit": "iter/sec",
            "range": "stddev: 0.000001314147075980662",
            "extra": "mean: 8.514699734076096 usec\nrounds: 60533"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 84911.95137592456,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015421065627564308",
            "extra": "mean: 11.776905179964269 usec\nrounds: 44421"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2244.5094219999773,
            "unit": "iter/sec",
            "range": "stddev: 0.000018428742586613183",
            "extra": "mean: 445.53165613755664 usec\nrounds: 1393"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1820.3664931864482,
            "unit": "iter/sec",
            "range": "stddev: 0.0000320220914478894",
            "extra": "mean: 549.3399289335175 usec\nrounds: 1182"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1996.1422441446439,
            "unit": "iter/sec",
            "range": "stddev: 0.00002332972992297951",
            "extra": "mean: 500.9663028440664 usec\nrounds: 1301"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49699333+dependabot[bot]@users.noreply.github.com",
            "name": "dependabot[bot]",
            "username": "dependabot[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1f7733d5f54f02c116b057ba0e22d60dfc9a61b4",
          "message": "build(deps): bump the actions group with 7 updates (#21)\n\n* build(deps): bump the actions group with 7 updates\n\nBumps the actions group with 7 updates:\n\n| Package | From | To |\n| --- | --- | --- |\n| [actions/checkout](https://github.com/actions/checkout) | `6` | `7` |\n| [hynek/build-and-inspect-python-package](https://github.com/hynek/build-and-inspect-python-package) | `2.17.0` | `2.18.0` |\n| [pypa/gh-action-pypi-publish](https://github.com/pypa/gh-action-pypi-publish) | `1.13.0` | `1.14.0` |\n| [astral-sh/setup-uv](https://github.com/astral-sh/setup-uv) | `8.0.0` | `8.2.0` |\n| [codecov/codecov-action](https://github.com/codecov/codecov-action) | `6.0.0` | `7.0.0` |\n| [benchmark-action/github-action-benchmark](https://github.com/benchmark-action/github-action-benchmark) | `1.22.0` | `1.22.1` |\n| [actions/github-script](https://github.com/actions/github-script) | `8` | `9` |\n\n\nUpdates `actions/checkout` from 6 to 7\n- [Release notes](https://github.com/actions/checkout/releases)\n- [Commits](https://github.com/actions/checkout/compare/v6...v7)\n\nUpdates `hynek/build-and-inspect-python-package` from 2.17.0 to 2.18.0\n- [Release notes](https://github.com/hynek/build-and-inspect-python-package/releases)\n- [Changelog](https://github.com/hynek/build-and-inspect-python-package/blob/main/CHANGELOG.md)\n- [Commits](https://github.com/hynek/build-and-inspect-python-package/compare/fe0a0fb1925ca263d076ca4f2c13e93a6e92a33e...d44ca7d91762de7a7d5436ddae667c6da6d1c3df)\n\nUpdates `pypa/gh-action-pypi-publish` from 1.13.0 to 1.14.0\n- [Release notes](https://github.com/pypa/gh-action-pypi-publish/releases)\n- [Commits](https://github.com/pypa/gh-action-pypi-publish/compare/ed0c53931b1dc9bd32cbe73a98c7f6766f8a527e...cef221092ed1bacb1cc03d23a2d87d1d172e277b)\n\nUpdates `astral-sh/setup-uv` from 8.0.0 to 8.2.0\n- [Release notes](https://github.com/astral-sh/setup-uv/releases)\n- [Commits](https://github.com/astral-sh/setup-uv/compare/cec208311dfd045dd5311c1add060b2062131d57...fac544c07dec837d0ccb6301d7b5580bf5edae39)\n\nUpdates `codecov/codecov-action` from 6.0.0 to 7.0.0\n- [Release notes](https://github.com/codecov/codecov-action/releases)\n- [Changelog](https://github.com/codecov/codecov-action/blob/main/CHANGELOG.md)\n- [Commits](https://github.com/codecov/codecov-action/compare/57e3a136b779b570ffcdbf80b3bdc90e7fab3de2...fb8b3582c8e4def4969c97caa2f19720cb33a72f)\n\nUpdates `benchmark-action/github-action-benchmark` from 1.22.0 to 1.22.1\n- [Release notes](https://github.com/benchmark-action/github-action-benchmark/releases)\n- [Changelog](https://github.com/benchmark-action/github-action-benchmark/blob/master/CHANGELOG.md)\n- [Commits](https://github.com/benchmark-action/github-action-benchmark/compare/a60cea5bc7b49e15c1f58f411161f99e0df48372...52576c92bccf6ac60c8223ec7eb2565637cae9ba)\n\nUpdates `actions/github-script` from 8 to 9\n- [Release notes](https://github.com/actions/github-script/releases)\n- [Commits](https://github.com/actions/github-script/compare/v8...v9)\n\n---\nupdated-dependencies:\n- dependency-name: actions/checkout\n  dependency-version: '7'\n  dependency-type: direct:production\n  update-type: version-update:semver-major\n  dependency-group: actions\n- dependency-name: hynek/build-and-inspect-python-package\n  dependency-version: 2.18.0\n  dependency-type: direct:production\n  update-type: version-update:semver-minor\n  dependency-group: actions\n- dependency-name: pypa/gh-action-pypi-publish\n  dependency-version: 1.14.0\n  dependency-type: direct:production\n  update-type: version-update:semver-minor\n  dependency-group: actions\n- dependency-name: astral-sh/setup-uv\n  dependency-version: 8.2.0\n  dependency-type: direct:production\n  update-type: version-update:semver-minor\n  dependency-group: actions\n- dependency-name: codecov/codecov-action\n  dependency-version: 7.0.0\n  dependency-type: direct:production\n  update-type: version-update:semver-major\n  dependency-group: actions\n- dependency-name: benchmark-action/github-action-benchmark\n  dependency-version: 1.22.1\n  dependency-type: direct:production\n  update-type: version-update:semver-patch\n  dependency-group: actions\n- dependency-name: actions/github-script\n  dependency-version: '9'\n  dependency-type: direct:production\n  update-type: version-update:semver-major\n  dependency-group: actions\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>\n\n* docs: fix VAR_KEYWORD heading line break in README\n\nSigned-off-by: nstarman <nstarman@users.noreply.github.com>\n\n---------\n\nSigned-off-by: dependabot[bot] <support@github.com>\nSigned-off-by: nstarman <nstarman@users.noreply.github.com>\nCo-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>\nCo-authored-by: nstarman <nstarman@users.noreply.github.com>",
          "timestamp": "2026-07-12T16:26:29-04:00",
          "tree_id": "f6220545d6cb727d8b5504b6879ee44122e39095",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/1f7733d5f54f02c116b057ba0e22d60dfc9a61b4"
        },
        "date": 1783888137324,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 26.861007154398585,
            "unit": "iter/sec",
            "range": "stddev: 0.0006942648707180631",
            "extra": "mean: 37.22868596296273 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 111997.25885741967,
            "unit": "iter/sec",
            "range": "stddev: 0.000001696649184750635",
            "extra": "mean: 8.928789956128032 usec\nrounds: 30546"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 125162.76556345663,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010711432515964504",
            "extra": "mean: 7.9895965505253015 usec\nrounds: 54443"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 121190.90834514075,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010025756346699949",
            "extra": "mean: 8.251444053477101 usec\nrounds: 62524"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 120849.34305786011,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011864611079968456",
            "extra": "mean: 8.27476570990726 usec\nrounds: 56127"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 250498.77899605068,
            "unit": "iter/sec",
            "range": "stddev: 8.23217089588755e-7",
            "extra": "mean: 3.992035426311462 usec\nrounds: 80985"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 123672.08863306507,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013861254077627554",
            "extra": "mean: 8.085898856022387 usec\nrounds: 61714"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 122972.15681547597,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010003633487610998",
            "extra": "mean: 8.131922102501097 usec\nrounds: 61260"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 88507.52484159428,
            "unit": "iter/sec",
            "range": "stddev: 0.000001484988322670854",
            "extra": "mean: 11.298474358985217 usec\nrounds: 45084"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2656.135876144347,
            "unit": "iter/sec",
            "range": "stddev: 0.000035986645355070115",
            "extra": "mean: 376.48676371617034 usec\nrounds: 1367"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2152.4171034223555,
            "unit": "iter/sec",
            "range": "stddev: 0.000029276391369940994",
            "extra": "mean: 464.59396666658813 usec\nrounds: 1110"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2369.2967512046735,
            "unit": "iter/sec",
            "range": "stddev: 0.000017446599955091834",
            "extra": "mean: 422.0661677316478 usec\nrounds: 1252"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49699333+dependabot[bot]@users.noreply.github.com",
            "name": "dependabot[bot]",
            "username": "dependabot[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "cb486cc437ee0552faa621d188bf2b413661d728",
          "message": "build(deps): bump tornado from 6.5.5 to 6.5.7 (#23)\n\nBumps [tornado](https://github.com/tornadoweb/tornado) from 6.5.5 to 6.5.7.\n- [Changelog](https://github.com/tornadoweb/tornado/blob/master/docs/releases.rst)\n- [Commits](https://github.com/tornadoweb/tornado/compare/v6.5.5...v6.5.7)\n\n---\nupdated-dependencies:\n- dependency-name: tornado\n  dependency-version: 6.5.7\n  dependency-type: indirect\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>\nCo-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
          "timestamp": "2026-07-12T20:06:39-04:00",
          "tree_id": "c0dab84117c822588d7d9d131c11b745c368d09f",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/cb486cc437ee0552faa621d188bf2b413661d728"
        },
        "date": 1783901431049,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 26.11291040830678,
            "unit": "iter/sec",
            "range": "stddev: 0.0011679282289314798",
            "extra": "mean: 38.29523344444555 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 112036.42892398988,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015550521295243715",
            "extra": "mean: 8.92566828132697 usec\nrounds: 29727"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 836.4776514371487,
            "unit": "iter/sec",
            "range": "stddev: 0.00015226576822517418",
            "extra": "mean: 1.1954892019911163 msec\nrounds: 703"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 851.6515827123853,
            "unit": "iter/sec",
            "range": "stddev: 0.00005584506729445588",
            "extra": "mean: 1.1741890936375021 msec\nrounds: 833"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 837.457985490635,
            "unit": "iter/sec",
            "range": "stddev: 0.0002913437306191186",
            "extra": "mean: 1.1940897541434725 msec\nrounds: 724"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1374.8003411537168,
            "unit": "iter/sec",
            "range": "stddev: 0.000026749226543182553",
            "extra": "mean: 727.3783472884589 usec\nrounds: 1051"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 123042.00866215353,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011330423804001741",
            "extra": "mean: 8.12730555095034 usec\nrounds: 54387"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 119697.0536378065,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011645231362216237",
            "extra": "mean: 8.354424520973744 usec\nrounds: 60699"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 117530.55524392583,
            "unit": "iter/sec",
            "range": "stddev: 0.0000024447362314028217",
            "extra": "mean: 8.50842572745934 usec\nrounds: 56158"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 248053.14744083086,
            "unit": "iter/sec",
            "range": "stddev: 9.807729496087952e-7",
            "extra": "mean: 4.031394119836896 usec\nrounds: 104113"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 125817.83894083402,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011054905198518022",
            "extra": "mean: 7.94799853834917 usec\nrounds: 58838"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 122587.100021019,
            "unit": "iter/sec",
            "range": "stddev: 0.000001947376333976446",
            "extra": "mean: 8.157465180500544 usec\nrounds: 61905"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 88076.28701416461,
            "unit": "iter/sec",
            "range": "stddev: 0.000001313918911045885",
            "extra": "mean: 11.353793783781756 usec\nrounds: 45719"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2633.073020670039,
            "unit": "iter/sec",
            "range": "stddev: 0.00002844729454649383",
            "extra": "mean: 379.7843782340414 usec\nrounds: 1121"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2193.459688132972,
            "unit": "iter/sec",
            "range": "stddev: 0.000020319146446455443",
            "extra": "mean: 455.90078787870476 usec\nrounds: 1155"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2291.480278156162,
            "unit": "iter/sec",
            "range": "stddev: 0.00002887834829763913",
            "extra": "mean: 436.39913008749494 usec\nrounds: 1253"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "db2eb1461bb7e60a5fe509d4c616c6410a562c84",
          "message": "💚 ci(prek): replace pre-commit with prek (#22)",
          "timestamp": "2026-07-12T21:11:32-04:00",
          "tree_id": "f4be41e06dafd6b4220ba5600ada17b1bd427abc",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/db2eb1461bb7e60a5fe509d4c616c6410a562c84"
        },
        "date": 1783905276578,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 28.699834429962078,
            "unit": "iter/sec",
            "range": "stddev: 0.000561628002755652",
            "extra": "mean: 34.843406586207315 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 99504.07075408274,
            "unit": "iter/sec",
            "range": "stddev: 0.0000025468447593625743",
            "extra": "mean: 10.049840096205001 usec\nrounds: 25359"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 779.7115301351994,
            "unit": "iter/sec",
            "range": "stddev: 0.00012206425767072243",
            "extra": "mean: 1.2825256025476541 msec\nrounds: 785"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 761.8063212708747,
            "unit": "iter/sec",
            "range": "stddev: 0.00010639146728629392",
            "extra": "mean: 1.312669601286271 msec\nrounds: 622"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 767.9163822819207,
            "unit": "iter/sec",
            "range": "stddev: 0.00014461769543791238",
            "extra": "mean: 1.3022251160060234 msec\nrounds: 681"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1177.0244331375034,
            "unit": "iter/sec",
            "range": "stddev: 0.00004038246651960478",
            "extra": "mean: 849.6000353487796 usec\nrounds: 1075"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 114199.97875128775,
            "unit": "iter/sec",
            "range": "stddev: 0.0000017383555689895396",
            "extra": "mean: 8.756569054867043 usec\nrounds: 46883"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 109932.37454913968,
            "unit": "iter/sec",
            "range": "stddev: 0.000017137413164515254",
            "extra": "mean: 9.096501409173152 usec\nrounds: 53577"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 104614.56573148714,
            "unit": "iter/sec",
            "range": "stddev: 0.000012593896714843345",
            "extra": "mean: 9.558898352325883 usec\nrounds: 52013"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 232021.89634527673,
            "unit": "iter/sec",
            "range": "stddev: 8.500285509950368e-7",
            "extra": "mean: 4.309938052190896 usec\nrounds: 98922"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 119180.75275070951,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013171908345291881",
            "extra": "mean: 8.390616579605776 usec\nrounds: 56648"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 115933.17899392165,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013627262392723934",
            "extra": "mean: 8.625658406662252 usec\nrounds: 57627"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 82033.91757581301,
            "unit": "iter/sec",
            "range": "stddev: 0.0000018070717331229664",
            "extra": "mean: 12.190079781034878 usec\nrounds: 42930"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2180.7501932133614,
            "unit": "iter/sec",
            "range": "stddev: 0.00002628121370258412",
            "extra": "mean: 458.5577949790242 usec\nrounds: 1434"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1668.9798604113603,
            "unit": "iter/sec",
            "range": "stddev: 0.000021442083588359493",
            "extra": "mean: 599.1684044369031 usec\nrounds: 1172"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1875.6921589642623,
            "unit": "iter/sec",
            "range": "stddev: 0.000029285439721572344",
            "extra": "mean: 533.1365252132789 usec\nrounds: 1289"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "524d2455ff761ded9e18f88cd252d4bbf4b17f6c",
          "message": "💚 ci: bump hynek/build-and-inspect-python-package to v3.0.1 (#25)\n\nv2.x pins Twine 6, which rejects packaging metadata 2.5 emitted by\ncurrent build backends, failing the distribution build. v3 ships Twine 7.\n\nCo-authored-by: Claude Fable 5.1 <noreply@anthropic.com>",
          "timestamp": "2026-09-07T11:49:32-04:00",
          "tree_id": "013bf76937e440da65199134199dc5410e656337",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/524d2455ff761ded9e18f88cd252d4bbf4b17f6c"
        },
        "date": 1788796351377,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 26.350737846034498,
            "unit": "iter/sec",
            "range": "stddev: 0.0014403797740439215",
            "extra": "mean: 37.949601481481444 msec\nrounds: 27"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 112250.57250432401,
            "unit": "iter/sec",
            "range": "stddev: 0.0000019062137435266648",
            "extra": "mean: 8.908640532425606 usec\nrounds: 25318"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 852.9927520336533,
            "unit": "iter/sec",
            "range": "stddev: 0.0001620670693331883",
            "extra": "mean: 1.172342903988177 msec\nrounds: 677"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 815.7263336037862,
            "unit": "iter/sec",
            "range": "stddev: 0.0002159063176895321",
            "extra": "mean: 1.225901333333342 msec\nrounds: 666"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 831.1988025847501,
            "unit": "iter/sec",
            "range": "stddev: 0.0002046475429437952",
            "extra": "mean: 1.2030816176471077 msec\nrounds: 748"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1356.5417002455458,
            "unit": "iter/sec",
            "range": "stddev: 0.00011355129884063858",
            "extra": "mean: 737.1686397985342 usec\nrounds: 1191"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 125467.18164648332,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011457873934493868",
            "extra": "mean: 7.9702117069753164 usec\nrounds: 56035"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 122725.15376245773,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011145188656887104",
            "extra": "mean: 8.148288833563518 usec\nrounds: 63476"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 119999.30985244484,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013329232805362595",
            "extra": "mean: 8.333381260522525 usec\nrounds: 64132"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 246326.0339117544,
            "unit": "iter/sec",
            "range": "stddev: 8.647345759560006e-7",
            "extra": "mean: 4.059660215851351 usec\nrounds: 107945"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 127816.0012062667,
            "unit": "iter/sec",
            "range": "stddev: 0.000001006131488251766",
            "extra": "mean: 7.823746561952143 usec\nrounds: 66971"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 122626.45638481168,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011286800115484275",
            "extra": "mean: 8.15484708179057 usec\nrounds: 63001"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 87773.95583509062,
            "unit": "iter/sec",
            "range": "stddev: 0.0000017899015445628637",
            "extra": "mean: 11.392901122957205 usec\nrounds: 49334"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2604.6307790636256,
            "unit": "iter/sec",
            "range": "stddev: 0.000042282957619620265",
            "extra": "mean: 383.9315760368553 usec\nrounds: 1302"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2088.3851814156455,
            "unit": "iter/sec",
            "range": "stddev: 0.00003285903641731136",
            "extra": "mean: 478.8388698114272 usec\nrounds: 1060"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2327.269182248694,
            "unit": "iter/sec",
            "range": "stddev: 0.00009260663585056288",
            "extra": "mean: 429.6881545235617 usec\nrounds: 1249"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8feff2bdd0d99b0161082174615f693cfad976b3",
          "message": "ci(prek): protect main and versions/ branches from direct commits (#26)\n\n* ci(prek): protect main and versions/ branches from direct commits\n* ci: explicitly set always_run: true on no-commit-to-branch\n* fix(ci): skip no-commit-to-branch in the full-suite CI run\n* fix(ci): don't clobber an existing SKIP when skipping no-commit-to-branch\n* docs(nox): clarify the no-commit-to-branch skip isn't CI-specific\n* docs: disambiguate \"never fires on push\" from the workflow's own push trigger\n\nCo-authored-by: Claude Sonnet 5 <noreply@anthropic.com>",
          "timestamp": "2026-09-15T16:52:13-04:00",
          "tree_id": "224082ffcf45255b36c20eb9703296905e675614",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/8feff2bdd0d99b0161082174615f693cfad976b3"
        },
        "date": 1789505818371,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 26.259063153792034,
            "unit": "iter/sec",
            "range": "stddev: 0.003667573197939468",
            "extra": "mean: 38.08208975862078 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 102352.91886817101,
            "unit": "iter/sec",
            "range": "stddev: 0.000002224126657448678",
            "extra": "mean: 9.770117071971193 usec\nrounds: 28333"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 791.1906632130682,
            "unit": "iter/sec",
            "range": "stddev: 0.00009761980400927206",
            "extra": "mean: 1.2639178474869077 msec\nrounds: 577"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 783.5678010235083,
            "unit": "iter/sec",
            "range": "stddev: 0.0001355157990974899",
            "extra": "mean: 1.2762137478004898 msec\nrounds: 682"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 781.7962026841336,
            "unit": "iter/sec",
            "range": "stddev: 0.000082984746605612",
            "extra": "mean: 1.279105726744015 msec\nrounds: 688"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1191.4276790398296,
            "unit": "iter/sec",
            "range": "stddev: 0.000041709750131117266",
            "extra": "mean: 839.3291658339674 usec\nrounds: 1001"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 119574.54540348084,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013944895024351244",
            "extra": "mean: 8.362983916231471 usec\nrounds: 52040"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 116703.7428246956,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013307330895827526",
            "extra": "mean: 8.568705474186306 usec\nrounds: 57068"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 114518.86416562958,
            "unit": "iter/sec",
            "range": "stddev: 0.0000020400900332943066",
            "extra": "mean: 8.732185804372735 usec\nrounds: 58201"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 240471.62546372108,
            "unit": "iter/sec",
            "range": "stddev: 7.962312688496712e-7",
            "extra": "mean: 4.158494783206203 usec\nrounds: 108496"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 122882.78697631203,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012185794897406455",
            "extra": "mean: 8.137836263371605 usec\nrounds: 60750"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 118902.06800640159,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012327692746750853",
            "extra": "mean: 8.410282653335859 usec\nrounds: 57965"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 83513.37039671074,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015844216538820746",
            "extra": "mean: 11.974130552386207 usec\nrounds: 43247"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2247.9638634152375,
            "unit": "iter/sec",
            "range": "stddev: 0.000024239942493949794",
            "extra": "mean: 444.8470085638929 usec\nrounds: 1518"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1776.578914485045,
            "unit": "iter/sec",
            "range": "stddev: 0.00002994708199890324",
            "extra": "mean: 562.8795838150863 usec\nrounds: 1211"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1926.2101795299293,
            "unit": "iter/sec",
            "range": "stddev: 0.000037103748772505215",
            "extra": "mean: 519.1541456000607 usec\nrounds: 1250"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b48d4b0f620a2125a99c08828ec8f713d2610a91",
          "message": "🎨 assets: add a logo, JAX's with the J's stem crossed into a + (#28)\n\njaxmore had no logo. It now has JAX's (the letters J, A and X built from\nrhombi on a triangular lattice) with the J's stem crossed, on the lattice,\nby a bar through the A, so the stem reads as a big +, in dark grey so it\nshows on dark backgrounds too. docs/_static/make_logo.py writes it as an\nSVG (3.7 KB), and as a PNG at any width on request:\n\n    uv run docs/_static/make_logo.py --size 2048 big.png\n\nJAX's shapes are copied from its logo, credited in the script with their\nApache-2.0 licence.\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-03T18:43:32-04:00",
          "tree_id": "679e05bab8adff4a7057864653e6677959f9f084",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/b48d4b0f620a2125a99c08828ec8f713d2610a91"
        },
        "date": 1791067582381,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 27.731188504528053,
            "unit": "iter/sec",
            "range": "stddev: 0.0005064028339859379",
            "extra": "mean: 36.06048113793306 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 99106.0764289986,
            "unit": "iter/sec",
            "range": "stddev: 0.0000023658912052572653",
            "extra": "mean: 10.090198664220333 usec\nrounds: 14673"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 765.9927490017639,
            "unit": "iter/sec",
            "range": "stddev: 0.00008060450568047303",
            "extra": "mean: 1.3054953866119394 msec\nrounds: 732"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 768.500817907298,
            "unit": "iter/sec",
            "range": "stddev: 0.00007745268554343989",
            "extra": "mean: 1.3012347894737402 msec\nrounds: 684"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 771.5747110382711,
            "unit": "iter/sec",
            "range": "stddev: 0.00006997217109981047",
            "extra": "mean: 1.296050772133716 msec\nrounds: 689"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1213.7803084286877,
            "unit": "iter/sec",
            "range": "stddev: 0.00004232346637160005",
            "extra": "mean: 823.8723210912532 usec\nrounds: 953"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 115146.87556001762,
            "unit": "iter/sec",
            "range": "stddev: 0.000001412363348214258",
            "extra": "mean: 8.684560437584548 usec\nrounds: 50821"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 112301.08427995608,
            "unit": "iter/sec",
            "range": "stddev: 0.0000016030813729625203",
            "extra": "mean: 8.904633525239113 usec\nrounds: 55761"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 109551.3824014371,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013560868195090092",
            "extra": "mean: 9.12813675263017 usec\nrounds: 51531"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 234506.8513187127,
            "unit": "iter/sec",
            "range": "stddev: 9.290996846705253e-7",
            "extra": "mean: 4.264267736216047 usec\nrounds: 103221"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 118377.10705000059,
            "unit": "iter/sec",
            "range": "stddev: 0.0000016424430714550545",
            "extra": "mean: 8.447579307522831 usec\nrounds: 57731"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 113306.61125550019,
            "unit": "iter/sec",
            "range": "stddev: 0.000001358964115364495",
            "extra": "mean: 8.825610340998153 usec\nrounds: 54753"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 79106.45393999983,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015860608312849955",
            "extra": "mean: 12.641193609291015 usec\nrounds: 45003"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2155.991089829946,
            "unit": "iter/sec",
            "range": "stddev: 0.000027264786928359672",
            "extra": "mean: 463.82380925279017 usec\nrounds: 1405"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1821.6487532574154,
            "unit": "iter/sec",
            "range": "stddev: 0.00005085571610842055",
            "extra": "mean: 548.9532481011124 usec\nrounds: 1185"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1974.9407019844525,
            "unit": "iter/sec",
            "range": "stddev: 0.00001882150856959252",
            "extra": "mean: 506.34431656362324 usec\nrounds: 1292"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49699333+dependabot[bot]@users.noreply.github.com",
            "name": "dependabot[bot]",
            "username": "dependabot[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "0725cc5ca30228f8663bc7462c51b4a5f035279b",
          "message": "build(deps): bump the actions group with 6 updates (#27)\n\nBumps the actions group with 6 updates:\n\n| Package | From | To |\n| --- | --- | --- |\n| [pypa/gh-action-pypi-publish](https://github.com/pypa/gh-action-pypi-publish) | `1.14.0` | `1.14.2` |\n| [astral-sh/setup-uv](https://github.com/astral-sh/setup-uv) | `8.2.0` | `10.2.0` |\n| [codecov/codecov-action](https://github.com/codecov/codecov-action) | `7.0.0` | `7.1.1` |\n| [benchmark-action/github-action-benchmark](https://github.com/benchmark-action/github-action-benchmark) | `1.22.1` | `1.22.2` |\n| [re-actors/alls-green](https://github.com/re-actors/alls-green) | `1.2.2` | `1.3.0` |\n| [actions/labeler](https://github.com/actions/labeler) | `6` | `7` |\n\n\nUpdates `pypa/gh-action-pypi-publish` from 1.14.0 to 1.14.2\n- [Release notes](https://github.com/pypa/gh-action-pypi-publish/releases)\n- [Commits](https://github.com/pypa/gh-action-pypi-publish/compare/cef221092ed1bacb1cc03d23a2d87d1d172e277b...dc37677b2e1c63e2034f94d8a5b11f265b73ba33)\n\nUpdates `astral-sh/setup-uv` from 8.2.0 to 10.2.0\n- [Release notes](https://github.com/astral-sh/setup-uv/releases)\n- [Commits](https://github.com/astral-sh/setup-uv/compare/fac544c07dec837d0ccb6301d7b5580bf5edae39...c18668ad3cf93ea998bef934396af7bb5c839dc7)\n\nUpdates `codecov/codecov-action` from 7.0.0 to 7.1.1\n- [Release notes](https://github.com/codecov/codecov-action/releases)\n- [Changelog](https://github.com/codecov/codecov-action/blob/main/CHANGELOG.md)\n- [Commits](https://github.com/codecov/codecov-action/compare/fb8b3582c8e4def4969c97caa2f19720cb33a72f...303a32d7a59b442fa8d48b6a1cc6825c09c847a5)\n\nUpdates `benchmark-action/github-action-benchmark` from 1.22.1 to 1.22.2\n- [Release notes](https://github.com/benchmark-action/github-action-benchmark/releases)\n- [Changelog](https://github.com/benchmark-action/github-action-benchmark/blob/master/CHANGELOG.md)\n- [Commits](https://github.com/benchmark-action/github-action-benchmark/compare/52576c92bccf6ac60c8223ec7eb2565637cae9ba...4322e5726e6334590d251fc4f92bec0efafc45dc)\n\nUpdates `re-actors/alls-green` from 1.2.2 to 1.3.0\n- [Release notes](https://github.com/re-actors/alls-green/releases)\n- [Commits](https://github.com/re-actors/alls-green/compare/05ac9388f0aebcb5727afa17fcccfecd6f8ec5fe...b5b5b37504aa4183270bd3d855c52a67f212be35)\n\nUpdates `actions/labeler` from 6 to 7\n- [Release notes](https://github.com/actions/labeler/releases)\n- [Commits](https://github.com/actions/labeler/compare/v6...v7)\n\n---\nupdated-dependencies:\n- dependency-name: pypa/gh-action-pypi-publish\n  dependency-version: 1.14.2\n  dependency-type: direct:production\n  update-type: version-update:semver-patch\n  dependency-group: actions\n- dependency-name: astral-sh/setup-uv\n  dependency-version: 10.2.0\n  dependency-type: direct:production\n  update-type: version-update:semver-major\n  dependency-group: actions\n- dependency-name: codecov/codecov-action\n  dependency-version: 7.1.1\n  dependency-type: direct:production\n  update-type: version-update:semver-minor\n  dependency-group: actions\n- dependency-name: benchmark-action/github-action-benchmark\n  dependency-version: 1.22.2\n  dependency-type: direct:production\n  update-type: version-update:semver-patch\n  dependency-group: actions\n- dependency-name: re-actors/alls-green\n  dependency-version: 1.3.0\n  dependency-type: direct:production\n  update-type: version-update:semver-minor\n  dependency-group: actions\n- dependency-name: actions/labeler\n  dependency-version: '7'\n  dependency-type: direct:production\n  update-type: version-update:semver-major\n  dependency-group: actions\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>\nCo-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-08T20:37:09-04:00",
          "tree_id": "c3d4d4bd7a459c36155ed1df65560ac0106e104b",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/0725cc5ca30228f8663bc7462c51b4a5f035279b"
        },
        "date": 1791507216629,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 27.522951940081775,
            "unit": "iter/sec",
            "range": "stddev: 0.002065610674294917",
            "extra": "mean: 36.333312000000134 msec\nrounds: 29"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 99750.66685692094,
            "unit": "iter/sec",
            "range": "stddev: 0.0000027343985263367837",
            "extra": "mean: 10.024995636714559 usec\nrounds: 27044"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 780.6663739672484,
            "unit": "iter/sec",
            "range": "stddev: 0.00009389638755781303",
            "extra": "mean: 1.2809569277566364 msec\nrounds: 789"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 771.9274851636145,
            "unit": "iter/sec",
            "range": "stddev: 0.00008514515102770931",
            "extra": "mean: 1.2954584714496133 msec\nrounds: 683"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 777.4978952051194,
            "unit": "iter/sec",
            "range": "stddev: 0.00008248450780397476",
            "extra": "mean: 1.2861771152913282 msec\nrounds: 824"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1219.1461018440764,
            "unit": "iter/sec",
            "range": "stddev: 0.00004585398117592588",
            "extra": "mean: 820.2462350389369 usec\nrounds: 1153"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 116884.89059015192,
            "unit": "iter/sec",
            "range": "stddev: 0.0000017494475796711993",
            "extra": "mean: 8.555425726550276 usec\nrounds: 50718"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 115230.25978244994,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013702724750883123",
            "extra": "mean: 8.678276017844265 usec\nrounds: 53348"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 113404.06625720732,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013539916227605165",
            "extra": "mean: 8.818025958010528 usec\nrounds: 53548"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 233019.88215670208,
            "unit": "iter/sec",
            "range": "stddev: 8.626886347883987e-7",
            "extra": "mean: 4.291479296721626 usec\nrounds: 106191"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 120037.47438504722,
            "unit": "iter/sec",
            "range": "stddev: 0.000001336528715876999",
            "extra": "mean: 8.330731757919823 usec\nrounds: 58779"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 116448.50765829616,
            "unit": "iter/sec",
            "range": "stddev: 0.000001254839013616981",
            "extra": "mean: 8.587486607680514 usec\nrounds: 57757"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 81416.55126669239,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015400770809431292",
            "extra": "mean: 12.282514850381549 usec\nrounds: 44679"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2187.8321146707044,
            "unit": "iter/sec",
            "range": "stddev: 0.000035651826410844455",
            "extra": "mean: 457.0734624902937 usec\nrounds: 1293"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1793.49773705023,
            "unit": "iter/sec",
            "range": "stddev: 0.000027115533197943768",
            "extra": "mean: 557.5697026775748 usec\nrounds: 1083"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1915.877199834614,
            "unit": "iter/sec",
            "range": "stddev: 0.00004361754639879093",
            "extra": "mean: 521.9541211129418 usec\nrounds: 1222"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "3d9709a77ac1afbd93bbf746a312b65ddacd9b2a",
          "message": "⚡️ perf(bounded_while_loop): single cond per step to avoid O(carry) copies (#30)\n\n* ⚡️ perf(bounded_while_loop): single cond per step to avoid O(carry) copies\n\nNested lax.cond made XLA copy the carry each scan step. Flatten to one\ncond gated on `not done and cond_fn(val)`. cond_fn is now also evaluated\nafter termination; documented.\n\nFixes #29\n\n* ⚡️ perf(bounded_while_loop): skip cond_fn after termination\n\nEvaluating cond_fn on the frozen carry made early-exit loops with an\nO(n) predicate ~2-3x slower than main. Gate cond_fn behind its own\nbool-returning cond (sequential, not nested), which keeps the carry\nin-place and restores the original semantics.\n\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-08T21:40:15-04:00",
          "tree_id": "ef08ff64f72b884c270c6a1cf8037b698fc77a06",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/3d9709a77ac1afbd93bbf746a312b65ddacd9b2a"
        },
        "date": 1791510886332,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 34.73203296630896,
            "unit": "iter/sec",
            "range": "stddev: 0.0009387632394111507",
            "extra": "mean: 28.79186487499963 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 111357.80821506486,
            "unit": "iter/sec",
            "range": "stddev: 0.0000028311402107239407",
            "extra": "mean: 8.980061802839225 usec\nrounds: 17750"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 43148.77878551672,
            "unit": "iter/sec",
            "range": "stddev: 0.000003307348085586891",
            "extra": "mean: 23.17562693884767 usec\nrounds: 22436"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 27629.188823653873,
            "unit": "iter/sec",
            "range": "stddev: 0.000005198657500948976",
            "extra": "mean: 36.1936069271741 usec\nrounds: 13743"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2834.620246569111,
            "unit": "iter/sec",
            "range": "stddev: 0.000022240611577133033",
            "extra": "mean: 352.7809417188607 usec\nrounds: 2711"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 980.4912894525922,
            "unit": "iter/sec",
            "range": "stddev: 0.00007238856935949468",
            "extra": "mean: 1.0198968728812465 msec\nrounds: 708"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 978.7990588934701,
            "unit": "iter/sec",
            "range": "stddev: 0.0000626397296176996",
            "extra": "mean: 1.0216601568155343 msec\nrounds: 829"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 920.8732653007717,
            "unit": "iter/sec",
            "range": "stddev: 0.00007384277957791058",
            "extra": "mean: 1.0859257594728675 msec\nrounds: 607"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1536.3448846673891,
            "unit": "iter/sec",
            "range": "stddev: 0.00007620593168060564",
            "extra": "mean: 650.8955183044691 usec\nrounds: 1038"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 140884.7209021151,
            "unit": "iter/sec",
            "range": "stddev: 0.000001416970735108343",
            "extra": "mean: 7.09800178185956 usec\nrounds: 62294"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 138400.7425474337,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011316789219315096",
            "extra": "mean: 7.2253947601276245 usec\nrounds: 61032"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 139189.1037564329,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011268096008130642",
            "extra": "mean: 7.184470429164489 usec\nrounds: 59535"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 261757.46762170005,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010077336017506073",
            "extra": "mean: 3.820330358044382 usec\nrounds: 108897"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 137948.15473002943,
            "unit": "iter/sec",
            "range": "stddev: 0.0000017386373344214305",
            "extra": "mean: 7.249100228684057 usec\nrounds: 65151"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 137080.19803696827,
            "unit": "iter/sec",
            "range": "stddev: 0.000001027111926036094",
            "extra": "mean: 7.294999674061724 usec\nrounds: 61361"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 101037.79237857062,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011686454968732613",
            "extra": "mean: 9.897286712809183 usec\nrounds: 44494"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2591.2823971165385,
            "unit": "iter/sec",
            "range": "stddev: 0.000027182909604134887",
            "extra": "mean: 385.90930927202476 usec\nrounds: 1607"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2144.591972443471,
            "unit": "iter/sec",
            "range": "stddev: 0.000020629598905565913",
            "extra": "mean: 466.2891649550641 usec\nrounds: 1558"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2296.4334392506294,
            "unit": "iter/sec",
            "range": "stddev: 0.00002161884595307476",
            "extra": "mean: 435.4578638805745 usec\nrounds: 1675"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "820dc9dbae59a395ba61a60afa27b6313853fe27",
          "message": "👷 ci: don't cancel CI runs on main (#34)\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-10T18:38:26-04:00",
          "tree_id": "0750c0ea690a789ca8bbd74c65e63400a86bad5a",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/820dc9dbae59a395ba61a60afa27b6313853fe27"
        },
        "date": 1791673419557,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 30.72475284888805,
            "unit": "iter/sec",
            "range": "stddev: 0.0016152358859848534",
            "extra": "mean: 32.54704781249984 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 97741.68676270069,
            "unit": "iter/sec",
            "range": "stddev: 0.000002292051474982685",
            "extra": "mean: 10.231049136974901 usec\nrounds: 27983"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 35923.49517849382,
            "unit": "iter/sec",
            "range": "stddev: 0.000004334404679509694",
            "extra": "mean: 27.83693499285855 usec\nrounds: 16029"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 21775.200018971154,
            "unit": "iter/sec",
            "range": "stddev: 0.000005526433239569535",
            "extra": "mean: 45.92380318567786 usec\nrounds: 10233"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2356.7312142630785,
            "unit": "iter/sec",
            "range": "stddev: 0.000012150144151239497",
            "extra": "mean: 424.31652534151544 usec\nrounds: 2269"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 771.0629551794241,
            "unit": "iter/sec",
            "range": "stddev: 0.00009358556051175678",
            "extra": "mean: 1.296910963343198 msec\nrounds: 682"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 769.3236572631423,
            "unit": "iter/sec",
            "range": "stddev: 0.00009238097591778463",
            "extra": "mean: 1.2998430381791264 msec\nrounds: 681"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 767.5998720676813,
            "unit": "iter/sec",
            "range": "stddev: 0.00015051167518364796",
            "extra": "mean: 1.3027620722581716 msec\nrounds: 775"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1197.5254019955742,
            "unit": "iter/sec",
            "range": "stddev: 0.000055467069795101653",
            "extra": "mean: 835.0553552630994 usec\nrounds: 988"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 118447.84048388936,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013425538841132907",
            "extra": "mean: 8.44253467108178 usec\nrounds: 52176"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 116559.6041608541,
            "unit": "iter/sec",
            "range": "stddev: 0.000001825929823685472",
            "extra": "mean: 8.579301613104178 usec\nrounds: 55359"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 115109.8059311628,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013593353852669378",
            "extra": "mean: 8.687357188300824 usec\nrounds: 53462"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 235282.1989526543,
            "unit": "iter/sec",
            "range": "stddev: 8.971064005343665e-7",
            "extra": "mean: 4.250215292323197 usec\nrounds: 97003"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 120763.99333367636,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013834979880199155",
            "extra": "mean: 8.280613884942964 usec\nrounds: 56680"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 117649.03899338981,
            "unit": "iter/sec",
            "range": "stddev: 0.000001417609401945278",
            "extra": "mean: 8.499856935135574 usec\nrounds: 57764"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 82428.4307302264,
            "unit": "iter/sec",
            "range": "stddev: 0.0000016102100933001725",
            "extra": "mean: 12.131736479041098 usec\nrounds: 42619"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2089.1510331860177,
            "unit": "iter/sec",
            "range": "stddev: 0.00008211897391860233",
            "extra": "mean: 478.66333458666713 usec\nrounds: 1330"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1741.8408013973378,
            "unit": "iter/sec",
            "range": "stddev: 0.00002436886854580838",
            "extra": "mean: 574.1052794249515 usec\nrounds: 1113"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1900.4852741016402,
            "unit": "iter/sec",
            "range": "stddev: 0.000019496960456209533",
            "extra": "mean: 526.1813988391466 usec\nrounds: 1206"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49699333+dependabot[bot]@users.noreply.github.com",
            "name": "dependabot[bot]",
            "username": "dependabot[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "804cddc998e33bd65eb1c078a5f05abeb1ace49d",
          "message": "build(deps): bump tornado from 6.5.8 to 6.5.9 (#33)\n\nBumps [tornado](https://github.com/tornadoweb/tornado) from 6.5.8 to 6.5.9.\n- [Changelog](https://github.com/tornadoweb/tornado/blob/master/docs/releases.rst)\n- [Commits](https://github.com/tornadoweb/tornado/compare/v6.5.8...v6.5.9)\n\n---\nupdated-dependencies:\n- dependency-name: tornado\n  dependency-version: 6.5.9\n  dependency-type: indirect\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>\nCo-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
          "timestamp": "2026-10-10T18:38:38-04:00",
          "tree_id": "c3f90601b0d2981bf76d67648644592f8894f926",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/804cddc998e33bd65eb1c078a5f05abeb1ace49d"
        },
        "date": 1791673613880,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 29.88328922637679,
            "unit": "iter/sec",
            "range": "stddev: 0.0021620521315459927",
            "extra": "mean: 33.46351843749984 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 96192.24357594756,
            "unit": "iter/sec",
            "range": "stddev: 0.000003119908735472784",
            "extra": "mean: 10.395848592620261 usec\nrounds: 23057"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 34741.05368766661,
            "unit": "iter/sec",
            "range": "stddev: 0.000006392844487069243",
            "extra": "mean: 28.784388895924852 usec\nrounds: 15724"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 21821.235310557342,
            "unit": "iter/sec",
            "range": "stddev: 0.000005769212527598636",
            "extra": "mean: 45.82691977645232 usec\nrounds: 9486"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2281.301350865838,
            "unit": "iter/sec",
            "range": "stddev: 0.00004404912653119813",
            "extra": "mean: 438.34629722218114 usec\nrounds: 2160"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 771.3149654671331,
            "unit": "iter/sec",
            "range": "stddev: 0.0000921790215799752",
            "extra": "mean: 1.296487226063827 msec\nrounds: 752"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 766.1548709037774,
            "unit": "iter/sec",
            "range": "stddev: 0.00008217460713911015",
            "extra": "mean: 1.3052191377708955 msec\nrounds: 646"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 777.4581095084425,
            "unit": "iter/sec",
            "range": "stddev: 0.00010148699099905618",
            "extra": "mean: 1.286242934210645 msec\nrounds: 684"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1184.409249602785,
            "unit": "iter/sec",
            "range": "stddev: 0.00005793953633105092",
            "extra": "mean: 844.3027613431505 usec\nrounds: 1102"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 118069.25999194862,
            "unit": "iter/sec",
            "range": "stddev: 0.0000014456928557760008",
            "extra": "mean: 8.46960504426124 usec\nrounds: 48927"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 114810.3904028181,
            "unit": "iter/sec",
            "range": "stddev: 0.0000020146161070625333",
            "extra": "mean: 8.710013061461154 usec\nrounds: 51449"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 115128.12353430275,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015784253112876306",
            "extra": "mean: 8.685974975541464 usec\nrounds: 52149"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 233103.27607905882,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010256117714771794",
            "extra": "mean: 4.289943997444473 usec\nrounds: 97192"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 122451.16252906475,
            "unit": "iter/sec",
            "range": "stddev: 0.0000014354492208756755",
            "extra": "mean: 8.166521079476416 usec\nrounds: 58066"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 115960.59301701868,
            "unit": "iter/sec",
            "range": "stddev: 0.0000016365643103826046",
            "extra": "mean: 8.62361923117483 usec\nrounds: 54994"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 81461.70937106168,
            "unit": "iter/sec",
            "range": "stddev: 0.0000022561029516599777",
            "extra": "mean: 12.275706067558144 usec\nrounds: 42241"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 1994.5231534862814,
            "unit": "iter/sec",
            "range": "stddev: 0.00009218174266331402",
            "extra": "mean: 501.37297140525686 usec\nrounds: 1224"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1755.4908553756457,
            "unit": "iter/sec",
            "range": "stddev: 0.00002991586781911161",
            "extra": "mean: 569.641247026614 usec\nrounds: 1093"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1789.2621876108915,
            "unit": "iter/sec",
            "range": "stddev: 0.000029363673833134713",
            "extra": "mean: 558.8895841672304 usec\nrounds: 1099"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2fee09a5667b43511fb71c70f08732ed0306ea78",
          "message": "⬆️ dep-bump: require jax>=0.7.2 and Python>=3.11 (#36)\n\nJAX 0.7 dropped Python 3.10, so the new floor means dropping it here too\n(3.10 reaches end of life on 2026-10-31). `jax.tree`, which the package\nalready imports, needs 0.4.25 at least, so the old 0.4.20 floor was\nalready wrong.\n\nUpdates `requires-python`, the classifiers, the CI matrix, the mypy and\npylint targets, and the lock.\n\nCo-authored-by: Claude Sonnet 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-22T18:25:54-04:00",
          "tree_id": "da7754da58023c64f0e83e1bd16d5e1ee874e2b7",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/2fee09a5667b43511fb71c70f08732ed0306ea78"
        },
        "date": 1792708119388,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 31.809203245840155,
            "unit": "iter/sec",
            "range": "stddev: 0.0023941625004297077",
            "extra": "mean: 31.43744256250036 msec\nrounds: 32"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 107616.18559105745,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015136628412738877",
            "extra": "mean: 9.292282517799038 usec\nrounds: 31821"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 39221.7869430732,
            "unit": "iter/sec",
            "range": "stddev: 0.0000026069039590600043",
            "extra": "mean: 25.496033657298877 usec\nrounds: 18629"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 22270.895564639373,
            "unit": "iter/sec",
            "range": "stddev: 0.000005005010736330001",
            "extra": "mean: 44.90165189350313 usec\nrounds: 13335"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2202.2374341335726,
            "unit": "iter/sec",
            "range": "stddev: 0.000022960579664028688",
            "extra": "mean: 454.0836444338394 usec\nrounds: 2039"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 883.0744751137255,
            "unit": "iter/sec",
            "range": "stddev: 0.000058550443610645634",
            "extra": "mean: 1.1324073203126117 msec\nrounds: 768"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 877.780263424975,
            "unit": "iter/sec",
            "range": "stddev: 0.000057890554291249025",
            "extra": "mean: 1.1392372802939779 msec\nrounds: 817"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 890.8135935759257,
            "unit": "iter/sec",
            "range": "stddev: 0.00005794256438572444",
            "extra": "mean: 1.1225693087885822 msec\nrounds: 842"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1401.058994777277,
            "unit": "iter/sec",
            "range": "stddev: 0.000027347723978502363",
            "extra": "mean: 713.7458192179607 usec\nrounds: 1228"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 125732.14090512814,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012673199359355376",
            "extra": "mean: 7.953415831474272 usec\nrounds: 56571"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 122089.69463779815,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012741048502102592",
            "extra": "mean: 8.190699493242953 usec\nrounds: 64338"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 122202.92166304916,
            "unit": "iter/sec",
            "range": "stddev: 9.521494706390424e-7",
            "extra": "mean: 8.183110406781482 usec\nrounds: 59471"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 245930.54123116223,
            "unit": "iter/sec",
            "range": "stddev: 7.32013468126448e-7",
            "extra": "mean: 4.066188749855394 usec\nrounds: 112816"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 126629.85884025827,
            "unit": "iter/sec",
            "range": "stddev: 9.673349291910748e-7",
            "extra": "mean: 7.897031625546433 usec\nrounds: 68489"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 121697.83086481928,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010504355812841678",
            "extra": "mean: 8.217073327385679 usec\nrounds: 66169"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 87942.63879238405,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011806313677272556",
            "extra": "mean: 11.371048375757875 usec\nrounds: 49777"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2734.70592518367,
            "unit": "iter/sec",
            "range": "stddev: 0.00009459185138119375",
            "extra": "mean: 365.670030839911 usec\nrounds: 1524"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2187.646726606497,
            "unit": "iter/sec",
            "range": "stddev: 0.00004379879045084267",
            "extra": "mean: 457.11219633309423 usec\nrounds: 1309"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2395.549738786451,
            "unit": "iter/sec",
            "range": "stddev: 0.00001859502371637999",
            "extra": "mean: 417.440716762819 usec\nrounds: 1038"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "0048b4058769c4961cb93dd90762c4cb8b5a099f",
          "message": "✨ feat(loop): add `loop` and `loop_strategies` (#35)\n\n* ✨ feat(loop): add `loop` and `loop_strategies`\n\n`jaxmore.loop(strategy, f, signature=...)` maps `f` over the broadcast\nbatch dimensions of its arguments with one of `Vectorize`, `VMap`,\n`Scan`, `NoLoop` or `Determine` (Scan on CPU, Vectorize elsewhere).\nThe strategy tags live in `jaxmore.loop_strategies`.\n\n* ♻️ refactor(loop): infer outputs, accept pytree args and kwargs\n\n- `Vectorize` is now nested `jax.vmap`, so no strategy needs or checks the\n  output part of `signature`, and pytree outputs may differ in core shape.\n- Positional arguments may be pytrees; a signature entry applies to every\n  leaf. Keyword arguments are passed to `f` unmapped.\n- `Determine` picks its strategy when called, not when built.\n\n* 🐛 fix(loop): build `Determine`'s candidates once, satisfy pylint\n\n- `Determine` built its scan/vectorize wrapper on every call; build both\n  once and only choose between them when called.\n- Silence pylint: `_signature` is unused by `NoLoop`, and the public\n  re-export repeats the private `__all__` by design.\n\n* 🐛 fix(loop): index instead of broadcasting, validate signatures, fix NoLoop\n\nFixes from two independent audits of #35:\n\n- `VMap`/`Scan` indexed-per-element instead of pre-broadcasting every\n  argument, so a shared argument is never copied (80 MB -> 68 B/9 KB on\n  the audit's example); empty batches fall back to the nested form.\n- `loop(NoLoop, f)` no longer rewraps `f` onto itself, which set\n  `f.__wrapped__ = f` and broke `inspect` and `jax.jit`.\n- Parse signatures strictly (`ValueError` when malformed), and check that\n  named core dimensions agree and fixed sizes match, which also catches\n  pytree leaves with different core dims.\n- Raise a clear `TypeError` when no positional array is mapped or the\n  strategy is not a strategy class; name the class when a tag is\n  instantiated; return arrays for scalar-batch `Vectorize`.\n- Tests: assert which `Determine` branch ran, cover the tag contract,\n  empty/partially broadcast batches and the new errors. Document the\n  changes and list `loop` in the README features.\n\n* ♻️ refactor(loop): one nested pass for every strategy\n\n`Scan` is now the same nested mapping as `Vectorize`, with `jax.lax.map`\nat each batch level instead of `jax.vmap`, so the flat-index machinery\n(`_element`, `_run_vmap`, `_run_scan`, `_pad`, `_unflatten`) and the\nempty-batch fallbacks go away. `VMap` runs as `Vectorize`; it stays a\nseparate tag for libraries that dispatch on it.\n\nAlso rebuild arguments from one treedef, look strategies up in a dict\nwithout the MRO walk, and drop the redundant strategy type check.\n\nCo-authored-by: Claude Sonnet 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-22T18:45:41-04:00",
          "tree_id": "b25be084548a10161d92792f0cdd8a290fb6a03b",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/0048b4058769c4961cb93dd90762c4cb8b5a099f"
        },
        "date": 1792709554414,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 33.22055919901648,
            "unit": "iter/sec",
            "range": "stddev: 0.0010610616784287488",
            "extra": "mean: 30.101841272726247 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 99765.17294085343,
            "unit": "iter/sec",
            "range": "stddev: 0.0000021663830306687026",
            "extra": "mean: 10.023537979459604 usec\nrounds: 29042"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 35824.54703400902,
            "unit": "iter/sec",
            "range": "stddev: 0.000004968779492834808",
            "extra": "mean: 27.913821186648317 usec\nrounds: 17275"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 20707.869225533774,
            "unit": "iter/sec",
            "range": "stddev: 0.000004565319015776713",
            "extra": "mean: 48.290820707277454 usec\nrounds: 11735"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2374.3079649341494,
            "unit": "iter/sec",
            "range": "stddev: 0.00000903222396809741",
            "extra": "mean: 421.1753549955912 usec\nrounds: 2262"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 796.4140603280072,
            "unit": "iter/sec",
            "range": "stddev: 0.00008908574508165457",
            "extra": "mean: 1.2556282589839574 msec\nrounds: 807"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 795.6959891306694,
            "unit": "iter/sec",
            "range": "stddev: 0.00009646783567163605",
            "extra": "mean: 1.2567613933715327 msec\nrounds: 694"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 780.6545183459972,
            "unit": "iter/sec",
            "range": "stddev: 0.00007790989042239742",
            "extra": "mean: 1.2809763813559147 msec\nrounds: 708"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1228.7114843432016,
            "unit": "iter/sec",
            "range": "stddev: 0.0000661897980549691",
            "extra": "mean: 813.8607091595163 usec\nrounds: 1059"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 118727.3380899986,
            "unit": "iter/sec",
            "range": "stddev: 0.0000014782226691018956",
            "extra": "mean: 8.422659987895733 usec\nrounds: 51107"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 116361.91055244845,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012462140511087815",
            "extra": "mean: 8.593877457428515 usec\nrounds: 54936"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 113255.42586269387,
            "unit": "iter/sec",
            "range": "stddev: 0.0000018146148969011274",
            "extra": "mean: 8.829599044661737 usec\nrounds: 57363"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 235847.0755465031,
            "unit": "iter/sec",
            "range": "stddev: 8.447089969879383e-7",
            "extra": "mean: 4.24003561495434 usec\nrounds: 106079"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 118137.23663273067,
            "unit": "iter/sec",
            "range": "stddev: 0.0000022461947463740015",
            "extra": "mean: 8.464731599477279 usec\nrounds: 59482"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 116371.58647320553,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012798623757344314",
            "extra": "mean: 8.593162904333603 usec\nrounds: 25162"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 82978.5060799178,
            "unit": "iter/sec",
            "range": "stddev: 0.0000015922885191452312",
            "extra": "mean: 12.051313614116955 usec\nrounds: 42801"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2073.8736041451552,
            "unit": "iter/sec",
            "range": "stddev: 0.000025587645704419997",
            "extra": "mean: 482.1894632350061 usec\nrounds: 1360"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1809.4955149281,
            "unit": "iter/sec",
            "range": "stddev: 0.0000212441143344934",
            "extra": "mean: 552.6402202990455 usec\nrounds: 1271"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1911.0034969832354,
            "unit": "iter/sec",
            "range": "stddev: 0.00002669313659063049",
            "extra": "mean: 523.2852800000778 usec\nrounds: 1275"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "69525022f6793e2e9f75bdd4108a89fdf2b41378",
          "message": "⚡️ perf(nn): jit `AbstractScanNNTrainer.run` with a new `jaxmore.filter_jit` (#38)\n\n* ✨ feat(filter_jit): add `filter_jit`, jit that traces arrays and keys on the rest\n\nArray leaves of the arguments are traced; every other leaf is static and\npart of the cache key, compared by value and type. Non-array outputs come\nback unchanged. Unhashable static leaves raise a TypeError naming the leaf,\nor run eagerly with `fallback=\"eager\"`. No equinox dependency.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ⚡️ perf(nn): jit `AbstractScanNNTrainer.run` so repeat calls reuse the program\n\n`run` scanned eagerly with a closure built per call, so every call\nrecompiled. The loop is now a module-level function jitted with\n`filter_jit`; the trainer goes in as a dict of its fields, so array\nfields are traced. Unhashable static parts fall back to eager. Add\n`jit=False` to opt out.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ♻️ refactor(filter_jit): drop the unreachable pytree-metadata error branch\n\nA treedef's hash leaves out pytree aux data, so an unhashable key always\nhas an unhashable static leaf. Find it with `next(...)` instead.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* 🎨 style(filter_jit): register `_Static` with the decorator form\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* ⚡️ perf(filter_jit): check each leaf once against a module-level type tuple\n\nBuilding `jax.Array | np.ndarray | np.generic` on every call and checking\neach leaf twice cost ~170 us for 200 leaves; now ~65 us.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* 🎨 style: inline `_is_array`, share `count_compiles`, fix a stale docstring\n\n- `_is_array` had one caller left; use `isinstance(x, _ARRAY_TYPES)`.\n- Move the duplicated compile-counting helper into a `tests/conftest.py`\n  fixture.\n- The class docstring named a `_run` method that doesn't exist; it's `run`.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-17T22:23:13-08:00",
          "tree_id": "b22bb66cbd4498262e0b8db65e0972b8bcf1387f",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/69525022f6793e2e9f75bdd4108a89fdf2b41378"
        },
        "date": 1794983562476,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 39.735350170434764,
            "unit": "iter/sec",
            "range": "stddev: 0.0004854079891533649",
            "extra": "mean: 25.16650780000056 msec\nrounds: 40"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 138113.9344398299,
            "unit": "iter/sec",
            "range": "stddev: 0.0000014384067819240918",
            "extra": "mean: 7.240399052100392 usec\nrounds: 31650"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 49725.70138444178,
            "unit": "iter/sec",
            "range": "stddev: 0.0000029244406200409637",
            "extra": "mean: 20.11032468438707 usec\nrounds: 21544"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 28255.405840727683,
            "unit": "iter/sec",
            "range": "stddev: 0.0000038107549726953875",
            "extra": "mean: 35.39145767846618 usec\nrounds: 15843"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2857.0210282538033,
            "unit": "iter/sec",
            "range": "stddev: 0.000009380486452426556",
            "extra": "mean: 350.01492467529897 usec\nrounds: 2695"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 1229.6254842355258,
            "unit": "iter/sec",
            "range": "stddev: 0.00003435078858597629",
            "extra": "mean: 813.2557537401015 usec\nrounds: 869"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 1217.3242563682127,
            "unit": "iter/sec",
            "range": "stddev: 0.00004127862752835298",
            "extra": "mean: 821.4738142024855 usec\nrounds: 1028"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 1201.3537053137247,
            "unit": "iter/sec",
            "range": "stddev: 0.0000905312837522882",
            "extra": "mean: 832.394319488828 usec\nrounds: 939"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1900.4827448036142,
            "unit": "iter/sec",
            "range": "stddev: 0.00007208683270488755",
            "extra": "mean: 526.1820991188924 usec\nrounds: 1362"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 184258.18158635678,
            "unit": "iter/sec",
            "range": "stddev: 9.721997730285794e-7",
            "extra": "mean: 5.427167420141544 usec\nrounds: 72775"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 182536.32071504643,
            "unit": "iter/sec",
            "range": "stddev: 8.548786448733805e-7",
            "extra": "mean: 5.478361764292811 usec\nrounds: 78377"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 179348.53853879494,
            "unit": "iter/sec",
            "range": "stddev: 7.353966538653458e-7",
            "extra": "mean: 5.575735426378675 usec\nrounds: 80522"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 359442.2607324316,
            "unit": "iter/sec",
            "range": "stddev: 5.400297553483315e-7",
            "extra": "mean: 2.78208799923056 usec\nrounds: 150399"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 189782.00498037058,
            "unit": "iter/sec",
            "range": "stddev: 7.671078355940224e-7",
            "extra": "mean: 5.269203474288468 usec\nrounds: 85485"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 179636.7495029025,
            "unit": "iter/sec",
            "range": "stddev: 7.336917454884658e-7",
            "extra": "mean: 5.566789661732565 usec\nrounds: 87055"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 133785.55886187544,
            "unit": "iter/sec",
            "range": "stddev: 8.45792105292264e-7",
            "extra": "mean: 7.474648299166821 usec\nrounds: 65351"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 3520.9722874055374,
            "unit": "iter/sec",
            "range": "stddev: 0.00002006401631870504",
            "extra": "mean: 284.01245973363217 usec\nrounds: 1577"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2952.7717885291067,
            "unit": "iter/sec",
            "range": "stddev: 0.000015979829452113602",
            "extra": "mean: 338.66484497203214 usec\nrounds: 1432"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 3142.3718188473013,
            "unit": "iter/sec",
            "range": "stddev: 0.000013411164042673138",
            "extra": "mean: 318.23095981265016 usec\nrounds: 1493"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "bb527a596e746e1a100cff1e0559f1dcd2d7b0ff",
          "message": "📝 docs(readme): say when a `filter_jit` call compiles again (#39)\n\nAdd the recompile rules: a new static Python number compiles again, static\nleaves compare with `==` and functions by identity, NumPy leaves are traced.\nNote the relation to `equinox.filter_jit`.\n\nCo-authored-by: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-17T22:36:49-08:00",
          "tree_id": "8e77eac6d8677125ba13055000db0a7e0cede935",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/bb527a596e746e1a100cff1e0559f1dcd2d7b0ff"
        },
        "date": 1794983987996,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 44.6802475441064,
            "unit": "iter/sec",
            "range": "stddev: 0.00038749873382386377",
            "extra": "mean: 22.381254692307678 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 167723.4894480813,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011731175469024958",
            "extra": "mean: 5.96219410465789 usec\nrounds: 36707"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 61767.538181448275,
            "unit": "iter/sec",
            "range": "stddev: 0.0000019006423867752082",
            "extra": "mean: 16.189733789655026 usec\nrounds: 24398"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 38789.8526844374,
            "unit": "iter/sec",
            "range": "stddev: 0.0000027185320982181098",
            "extra": "mean: 25.779938071309118 usec\nrounds: 9737"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 3669.670500867023,
            "unit": "iter/sec",
            "range": "stddev: 0.000010792722887058179",
            "extra": "mean: 272.5040299295898 usec\nrounds: 3408"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 1262.2536594861747,
            "unit": "iter/sec",
            "range": "stddev: 0.00010043052810594716",
            "extra": "mean: 792.2337895277482 usec\nrounds: 974"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 1256.358731401055,
            "unit": "iter/sec",
            "range": "stddev: 0.00012157160560790304",
            "extra": "mean: 795.9510090599911 usec\nrounds: 883"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 1218.4074371687425,
            "unit": "iter/sec",
            "range": "stddev: 0.00009277916036183052",
            "extra": "mean: 820.7435127971119 usec\nrounds: 1094"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1794.7357667187155,
            "unit": "iter/sec",
            "range": "stddev: 0.00006759862299281983",
            "extra": "mean: 557.1850845923034 usec\nrounds: 1324"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 176275.43197427335,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010662644471992513",
            "extra": "mean: 5.6729402889561245 usec\nrounds: 70255"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 183051.1970746549,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010009331525642317",
            "extra": "mean: 5.4629525290247845 usec\nrounds: 82008"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 183073.14535517746,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012522556497843208",
            "extra": "mean: 5.462297586354978 usec\nrounds: 69190"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 365721.0743825031,
            "unit": "iter/sec",
            "range": "stddev: 5.808821237804657e-7",
            "extra": "mean: 2.734324243382574 usec\nrounds: 129887"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 196850.3992836528,
            "unit": "iter/sec",
            "range": "stddev: 9.203560225037007e-7",
            "extra": "mean: 5.079999855926347 usec\nrounds: 76348"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 187751.6325020622,
            "unit": "iter/sec",
            "range": "stddev: 9.499493184738889e-7",
            "extra": "mean: 5.32618537944812 usec\nrounds: 73595"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 147852.19035947023,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011098930445912404",
            "extra": "mean: 6.76351156901172 usec\nrounds: 67940"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 3750.4645723021026,
            "unit": "iter/sec",
            "range": "stddev: 0.000024105623166828033",
            "extra": "mean: 266.63363450629316 usec\nrounds: 1762"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 3117.1697353839454,
            "unit": "iter/sec",
            "range": "stddev: 0.000019654951960587567",
            "extra": "mean: 320.80383324933985 usec\nrounds: 1985"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 3378.392898340067,
            "unit": "iter/sec",
            "range": "stddev: 0.0000190135743085641",
            "extra": "mean: 295.9987278245044 usec\nrounds: 2142"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49699333+dependabot[bot]@users.noreply.github.com",
            "name": "dependabot[bot]",
            "username": "dependabot[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "92d87bcd5d567247a4c4a6dd6525ce41f221f2ef",
          "message": "build(deps): bump virtualenv from 20.36.1 to 21.14.9 (#37)\n\nBumps [virtualenv](https://github.com/pypa/virtualenv) from 20.36.1 to 21.14.9.\n- [Release notes](https://github.com/pypa/virtualenv/releases)\n- [Changelog](https://github.com/pypa/virtualenv/blob/main/docs/changelog.rst)\n- [Commits](https://github.com/pypa/virtualenv/compare/20.36.1...21.14.9)\n\n---\nupdated-dependencies:\n- dependency-name: virtualenv\n  dependency-version: 21.14.9\n  dependency-type: indirect\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>\nCo-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
          "timestamp": "2026-11-18T00:04:33-08:00",
          "tree_id": "d345a61755e48f6f19973b46cca1197458e0c289",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/92d87bcd5d567247a4c4a6dd6525ce41f221f2ef"
        },
        "date": 1794989259837,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 32.62705308418377,
            "unit": "iter/sec",
            "range": "stddev: 0.0011466451379703994",
            "extra": "mean: 30.64941223529495 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 97853.0861603237,
            "unit": "iter/sec",
            "range": "stddev: 0.0000022133006655329",
            "extra": "mean: 10.219401750513905 usec\nrounds: 27649"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 35698.86195900084,
            "unit": "iter/sec",
            "range": "stddev: 0.000005513435236449566",
            "extra": "mean: 28.012097448609776 usec\nrounds: 16501"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 20738.156282389544,
            "unit": "iter/sec",
            "range": "stddev: 0.000004668880314080024",
            "extra": "mean: 48.220294339723026 usec\nrounds: 12455"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2344.1060125632757,
            "unit": "iter/sec",
            "range": "stddev: 0.000033380133860506286",
            "extra": "mean: 426.6018664004457 usec\nrounds: 2253"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 823.4907895708469,
            "unit": "iter/sec",
            "range": "stddev: 0.00008868002807219542",
            "extra": "mean: 1.214342664987351 msec\nrounds: 794"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 819.1220604438611,
            "unit": "iter/sec",
            "range": "stddev: 0.0001072369182468495",
            "extra": "mean: 1.2208192750395783 msec\nrounds: 629"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 819.709857626151,
            "unit": "iter/sec",
            "range": "stddev: 0.0000582121928390353",
            "extra": "mean: 1.2199438504935909 msec\nrounds: 709"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1312.407212486185,
            "unit": "iter/sec",
            "range": "stddev: 0.000025046718896094364",
            "extra": "mean: 761.9586287594609 usec\nrounds: 1064"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 136852.66036508855,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011726753530305843",
            "extra": "mean: 7.307128683740974 usec\nrounds: 53037"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 133965.04050021095,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011755824239782118",
            "extra": "mean: 7.4646340288937205 usec\nrounds: 58133"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 130322.60257026323,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012373065795614742",
            "extra": "mean: 7.673266035804123 usec\nrounds: 56748"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 277690.00909882656,
            "unit": "iter/sec",
            "range": "stddev: 7.483330018126928e-7",
            "extra": "mean: 3.6011378415998827 usec\nrounds: 97953"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 140045.92634122504,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013118427099659542",
            "extra": "mean: 7.1405147305997145 usec\nrounds: 58959"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 134672.82070524382,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011515378153744724",
            "extra": "mean: 7.425403245905746 usec\nrounds: 58473"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 98518.8098597861,
            "unit": "iter/sec",
            "range": "stddev: 0.0000014069019419553996",
            "extra": "mean: 10.150345923009217 usec\nrounds: 44481"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2113.9953261824653,
            "unit": "iter/sec",
            "range": "stddev: 0.000028990464324605995",
            "extra": "mean: 473.03794271193533 usec\nrounds: 1379"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 1815.156657836024,
            "unit": "iter/sec",
            "range": "stddev: 0.000028522203614830887",
            "extra": "mean: 550.916636138817 usec\nrounds: 1212"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 1949.6710793471032,
            "unit": "iter/sec",
            "range": "stddev: 0.000029092181826103312",
            "extra": "mean: 512.9070285716479 usec\nrounds: 1225"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "363828d9d25701db237b7153256ba41ed23de68e",
          "message": "🐛 fix(nn): make `run`'s jit opt-in and fix its jitted path (#40)\n\n`AbstractScanNNTrainer.run` runs eagerly by default again (`jit=False`), as in\n0.5.0. `run(..., jit=True)` runs the training loop under `filter_jit`, so a\nrepeat call with the same shapes and static values reuses the compiled program.\n\nWith `jit=True`, `run` now gives the same results as the eager loop:\n\n- `num_epochs` and `batch_size` accept any integer with `__index__`, including\n  NumPy ints, and `show_pbar` is passed as a Python bool.\n- Inside jit the trainer is rebuilt from its stored state\n  (`object.__getstate__`) without rerunning `__init__` or `__post_init__`, so\n  `InitVar`-derived values, `init=False` fields and extra slots are kept.\n- The final carry is unpacked outside jit, with the static part packed from the\n  concrete initial carry, so carries and static parts that aren't pytrees come\n  back holding concrete arrays.\n- If the arguments can't be flattened or hashed, the loop runs eagerly.\n\n`filter_jit`:\n\n- Traces a NumPy value exactly when `jax.jit` accepts it\n  (`jax.core.valid_jaxtype`): bfloat16 and int4 are traced; strings, datetimes,\n  object and masked arrays, and scalar types such as `np.longdouble` are static.\n- Puts the static leaves' types ahead of their values in the cache key.\n- Takes `fallback` on any failure to flatten or hash the arguments. With\n  `fallback=\"raise\"` it raises a `TypeError` naming the unhashable leaf, or\n  passing on JAX's message when the arguments can't be flattened.\n\nThe docs now say what is traced under `jit=True` (including `epoch_data` and\nthe carry), how static leaves are compared, and when a call compiles again.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-18T14:27:27-08:00",
          "tree_id": "d504e3654eb9074457d1d265c79a53692c0baa57",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/363828d9d25701db237b7153256ba41ed23de68e"
        },
        "date": 1795041040934,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 33.71391771922162,
            "unit": "iter/sec",
            "range": "stddev: 0.0008858639587949143",
            "extra": "mean: 29.66134070588483 msec\nrounds: 34"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 108068.23383980482,
            "unit": "iter/sec",
            "range": "stddev: 0.000001547500667917252",
            "extra": "mean: 9.25341300092266 usec\nrounds: 30121"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 39425.962324011314,
            "unit": "iter/sec",
            "range": "stddev: 0.0000038675640257254035",
            "extra": "mean: 25.36399725089214 usec\nrounds: 18915"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 22482.747172849275,
            "unit": "iter/sec",
            "range": "stddev: 0.000004875832699945717",
            "extra": "mean: 44.47855025508738 usec\nrounds: 9601"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2238.364785055247,
            "unit": "iter/sec",
            "range": "stddev: 0.000013940893788789776",
            "extra": "mean: 446.75470534411494 usec\nrounds: 2077"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 913.9308382240176,
            "unit": "iter/sec",
            "range": "stddev: 0.00004373127086878427",
            "extra": "mean: 1.0941746991963144 msec\nrounds: 871"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 904.6999802024299,
            "unit": "iter/sec",
            "range": "stddev: 0.00006693073655815088",
            "extra": "mean: 1.1053388105261661 msec\nrounds: 760"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 913.5748084399593,
            "unit": "iter/sec",
            "range": "stddev: 0.00003468116522652875",
            "extra": "mean: 1.094601110671629 msec\nrounds: 759"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1475.6992630866982,
            "unit": "iter/sec",
            "range": "stddev: 0.00013241783061367212",
            "extra": "mean: 677.6448460835542 usec\nrounds: 1098"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 144400.50216014078,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010058488503657248",
            "extra": "mean: 6.925183673468086 usec\nrounds: 60515"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 140879.72907855327,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010863786754876527",
            "extra": "mean: 7.098253286975084 usec\nrounds: 64421"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 137245.20091646226,
            "unit": "iter/sec",
            "range": "stddev: 9.80100912541015e-7",
            "extra": "mean: 7.28622926938389 usec\nrounds: 62878"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 279241.085160107,
            "unit": "iter/sec",
            "range": "stddev: 0.00000228158724388375",
            "extra": "mean: 3.5811349158259977 usec\nrounds: 119304"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 147598.8886590408,
            "unit": "iter/sec",
            "range": "stddev: 9.268292113860482e-7",
            "extra": "mean: 6.775118763326458 usec\nrounds: 68767"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 140997.26459951492,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010425422334528464",
            "extra": "mean: 7.092336172906438 usec\nrounds: 64797"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 103805.2117548791,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012148795005914416",
            "extra": "mean: 9.633427677613668 usec\nrounds: 50026"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2700.1748972130863,
            "unit": "iter/sec",
            "range": "stddev: 0.000029671928491132433",
            "extra": "mean: 370.3463805370991 usec\nrounds: 1490"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2044.963607832915,
            "unit": "iter/sec",
            "range": "stddev: 0.00002056198915604756",
            "extra": "mean: 489.0062572114514 usec\nrounds: 1248"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2339.1581100173607,
            "unit": "iter/sec",
            "range": "stddev: 0.00002777339867781184",
            "extra": "mean: 427.50423569810687 usec\nrounds: 1311"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "49699333+dependabot[bot]@users.noreply.github.com",
            "name": "dependabot[bot]",
            "username": "dependabot[bot]"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "2de97dba022e731223d6cdb15f7625ed44c635ab",
          "message": "build(deps): bump virtualenv from 21.14.9 to 21.14.13 (#43)\n\nBumps [virtualenv](https://github.com/pypa/virtualenv) from 21.14.9 to 21.14.13.\n- [Release notes](https://github.com/pypa/virtualenv/releases)\n- [Changelog](https://github.com/pypa/virtualenv/blob/main/docs/changelog.rst)\n- [Commits](https://github.com/pypa/virtualenv/compare/21.14.9...21.14.13)\n\n---\nupdated-dependencies:\n- dependency-name: virtualenv\n  dependency-version: 21.14.13\n  dependency-type: indirect\n...\n\nSigned-off-by: dependabot[bot] <support@github.com>\nCo-authored-by: dependabot[bot] <49699333+dependabot[bot]@users.noreply.github.com>",
          "timestamp": "2026-12-09T01:39:16-05:00",
          "tree_id": "23c5b0663f01e0f2a4c1856b6261e244c4793a56",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/2de97dba022e731223d6cdb15f7625ed44c635ab"
        },
        "date": 1796804117131,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 44.11482420910646,
            "unit": "iter/sec",
            "range": "stddev: 0.001024507563700772",
            "extra": "mean: 22.668117076925213 msec\nrounds: 39"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 150113.73168401385,
            "unit": "iter/sec",
            "range": "stddev: 0.0000012148963498358413",
            "extra": "mean: 6.661615754813013 usec\nrounds: 35735"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 56491.585878533086,
            "unit": "iter/sec",
            "range": "stddev: 0.0000018813394849153353",
            "extra": "mean: 17.701751233363797 usec\nrounds: 13378"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 35316.53309922129,
            "unit": "iter/sec",
            "range": "stddev: 0.0000033250406452904445",
            "extra": "mean: 28.315350127672907 usec\nrounds: 13318"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 3563.578839307505,
            "unit": "iter/sec",
            "range": "stddev: 0.000007049234631966536",
            "extra": "mean: 280.6167746226503 usec\nrounds: 3310"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 1296.9104512096942,
            "unit": "iter/sec",
            "range": "stddev: 0.00007841262769734166",
            "extra": "mean: 771.0632596624148 usec\nrounds: 1009"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 1283.6076149631458,
            "unit": "iter/sec",
            "range": "stddev: 0.00007931064702295341",
            "extra": "mean: 779.0542751093849 usec\nrounds: 916"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 1299.9279886469528,
            "unit": "iter/sec",
            "range": "stddev: 0.0000744139233616884",
            "extra": "mean: 769.2733818593007 usec\nrounds: 893"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 2093.0906090825542,
            "unit": "iter/sec",
            "range": "stddev: 0.00005337692421818725",
            "extra": "mean: 477.7624034338012 usec\nrounds: 1165"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 199362.87167736958,
            "unit": "iter/sec",
            "range": "stddev: 9.557122339970296e-7",
            "extra": "mean: 5.015979111789218 usec\nrounds: 73965"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 190758.0539956303,
            "unit": "iter/sec",
            "range": "stddev: 8.814115095351152e-7",
            "extra": "mean: 5.242242615994116 usec\nrounds: 82204"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 195537.57562180352,
            "unit": "iter/sec",
            "range": "stddev: 8.201588051255906e-7",
            "extra": "mean: 5.114106569133991 usec\nrounds: 77574"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 390692.2222359175,
            "unit": "iter/sec",
            "range": "stddev: 6.353367407563872e-7",
            "extra": "mean: 2.5595595281550167 usec\nrounds: 132433"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 208274.2565691878,
            "unit": "iter/sec",
            "range": "stddev: 8.022424391280048e-7",
            "extra": "mean: 4.801361514728558 usec\nrounds: 77640"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 201538.73664819796,
            "unit": "iter/sec",
            "range": "stddev: 8.698961552476544e-7",
            "extra": "mean: 4.961825287937476 usec\nrounds: 78432"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 143553.67375821236,
            "unit": "iter/sec",
            "range": "stddev: 0.000001021674584490735",
            "extra": "mean: 6.966035586691437 usec\nrounds: 62692"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 3743.0909625821732,
            "unit": "iter/sec",
            "range": "stddev: 0.000019111920202233118",
            "extra": "mean: 267.1588828581792 usec\nrounds: 1750"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 3003.0760705073235,
            "unit": "iter/sec",
            "range": "stddev: 0.000016625439317286574",
            "extra": "mean: 332.99189781465157 usec\nrounds: 1693"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 3075.197546812507,
            "unit": "iter/sec",
            "range": "stddev: 0.00003361558475140093",
            "extra": "mean: 325.1823613856991 usec\nrounds: 1818"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "9a16f39ba78c45221ad7de6445715b245d0e9135",
          "message": "✨ feat(nn): resumable epochs in `AbstractScanNNTrainer.run` (#42)\n\nAdds `EpochWindow(start, total)` and a `window=` keyword to `AbstractScanNNTrainer.run`, so a long training can run as several calls and match one uninterrupted run.\n\nWith a window, the hooks get the global `epoch_idx` (`start + arange(num_epochs)`), the per-epoch keys are `jr.fold_in(key, epoch_idx)`, and when `total` is set the hooks also receive `total_epochs` as a keyword (read it through `**kw`). Without a window, `run` gives the same results as before, bit for bit.\n\nTests check that a chunked run matches a single run (params, losses, schedule values) eagerly, under `run(jit=True)` and under an outer `jax.jit` with a traced start, for threefry, rbg and unsafe_rbg keys. The README and docstrings explain how to resume a schedule.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-09T03:32:26-05:00",
          "tree_id": "e2e1f1a14a656045c8c167aac84e4d2d4c5edf00",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/9a16f39ba78c45221ad7de6445715b245d0e9135"
        },
        "date": 1796809759929,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 30.773501327803885,
            "unit": "iter/sec",
            "range": "stddev: 0.0017222025763275208",
            "extra": "mean: 32.4954898484853 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 104980.04565049022,
            "unit": "iter/sec",
            "range": "stddev: 0.000003038898467405616",
            "extra": "mean: 9.525619786157241 usec\nrounds: 30304"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 39241.35469416025,
            "unit": "iter/sec",
            "range": "stddev: 0.000003941039022486786",
            "extra": "mean: 25.48332002790964 usec\nrounds: 18639"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 21993.159256357376,
            "unit": "iter/sec",
            "range": "stddev: 0.000006036704295331097",
            "extra": "mean: 45.46868361856373 usec\nrounds: 10225"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2230.5691975826944,
            "unit": "iter/sec",
            "range": "stddev: 0.000017384622699045466",
            "extra": "mean: 448.31606259232706 usec\nrounds: 2029"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 899.003708886078,
            "unit": "iter/sec",
            "range": "stddev: 0.00003708889007622306",
            "extra": "mean: 1.112342463235288 msec\nrounds: 816"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 891.9259167782799,
            "unit": "iter/sec",
            "range": "stddev: 0.00004627887567381187",
            "extra": "mean: 1.121169349593623 msec\nrounds: 738"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 898.9549798406517,
            "unit": "iter/sec",
            "range": "stddev: 0.000049050396616297306",
            "extra": "mean: 1.1124027592319021 msec\nrounds: 677"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1464.0596068939988,
            "unit": "iter/sec",
            "range": "stddev: 0.00005696683337954161",
            "extra": "mean: 683.0322995670233 usec\nrounds: 1155"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 144049.20796491814,
            "unit": "iter/sec",
            "range": "stddev: 0.000001124119808864634",
            "extra": "mean: 6.942072185801541 usec\nrounds: 57255"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 139715.94656534714,
            "unit": "iter/sec",
            "range": "stddev: 0.0000011215910995752302",
            "extra": "mean: 7.15737912946312 usec\nrounds: 65777"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 134671.01721550262,
            "unit": "iter/sec",
            "range": "stddev: 0.00000121110218657871",
            "extra": "mean: 7.425502685553972 usec\nrounds: 59578"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 280644.05524120835,
            "unit": "iter/sec",
            "range": "stddev: 7.126936216230433e-7",
            "extra": "mean: 3.563232433840505 usec\nrounds: 109842"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 142781.12516988555,
            "unit": "iter/sec",
            "range": "stddev: 0.000001506491174368377",
            "extra": "mean: 7.003726849821137 usec\nrounds: 67926"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 139778.38893766885,
            "unit": "iter/sec",
            "range": "stddev: 0.000001308883535786648",
            "extra": "mean: 7.154181755850171 usec\nrounds: 67101"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 102133.43744731195,
            "unit": "iter/sec",
            "range": "stddev: 0.000001171552266782547",
            "extra": "mean: 9.791112734415451 usec\nrounds: 50925"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2582.503759573209,
            "unit": "iter/sec",
            "range": "stddev: 0.00003775208574439744",
            "extra": "mean: 387.2211207023615 usec\nrounds: 1367"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2084.3839121691303,
            "unit": "iter/sec",
            "range": "stddev: 0.00004248701829697618",
            "extra": "mean: 479.75806863685784 usec\nrounds: 1049"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2332.6817940239503,
            "unit": "iter/sec",
            "range": "stddev: 0.00003055869740132422",
            "extra": "mean: 428.6911324818839 usec\nrounds: 1253"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "9a16f39ba78c45221ad7de6445715b245d0e9135",
          "message": "✨ feat(nn): resumable epochs in `AbstractScanNNTrainer.run` (#42)\n\nAdds `EpochWindow(start, total)` and a `window=` keyword to `AbstractScanNNTrainer.run`, so a long training can run as several calls and match one uninterrupted run.\n\nWith a window, the hooks get the global `epoch_idx` (`start + arange(num_epochs)`), the per-epoch keys are `jr.fold_in(key, epoch_idx)`, and when `total` is set the hooks also receive `total_epochs` as a keyword (read it through `**kw`). Without a window, `run` gives the same results as before, bit for bit.\n\nTests check that a chunked run matches a single run (params, losses, schedule values) eagerly, under `run(jit=True)` and under an outer `jax.jit` with a traced start, for threefry, rbg and unsafe_rbg keys. The README and docstrings explain how to resume a schedule.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-12-09T03:32:26-05:00",
          "tree_id": "e2e1f1a14a656045c8c167aac84e4d2d4c5edf00",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/9a16f39ba78c45221ad7de6445715b245d0e9135"
        },
        "date": 1796832522144,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 44.31698635308639,
            "unit": "iter/sec",
            "range": "stddev: 0.0008139085900721202",
            "extra": "mean: 22.564711238095196 msec\nrounds: 42"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 139638.992784209,
            "unit": "iter/sec",
            "range": "stddev: 0.000001998661580071706",
            "extra": "mean: 7.161323496119376 usec\nrounds: 39781"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 49459.33120012929,
            "unit": "iter/sec",
            "range": "stddev: 0.00000323082728406087",
            "extra": "mean: 20.218631666361592 usec\nrounds: 23476"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 29113.932350705014,
            "unit": "iter/sec",
            "range": "stddev: 0.00000317429243570079",
            "extra": "mean: 34.347816294757045 usec\nrounds: 16668"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2829.594844127794,
            "unit": "iter/sec",
            "range": "stddev: 0.00003139842770775107",
            "extra": "mean: 353.4074859074901 usec\nrounds: 2661"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 1230.0054452269721,
            "unit": "iter/sec",
            "range": "stddev: 0.00004192064596317769",
            "extra": "mean: 813.0045308990243 usec\nrounds: 1068"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 1225.3393787977243,
            "unit": "iter/sec",
            "range": "stddev: 0.00003740222443571559",
            "extra": "mean: 816.1004349514807 usec\nrounds: 1030"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 1213.5620497485825,
            "unit": "iter/sec",
            "range": "stddev: 0.00004159938749591236",
            "extra": "mean: 824.0204942196183 usec\nrounds: 1038"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1958.6960218137854,
            "unit": "iter/sec",
            "range": "stddev: 0.000021111695944858198",
            "extra": "mean: 510.543743829113 usec\nrounds: 1499"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 182313.43083056112,
            "unit": "iter/sec",
            "range": "stddev: 9.077866559497303e-7",
            "extra": "mean: 5.485059413584194 usec\nrounds: 73872"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 175969.02954869324,
            "unit": "iter/sec",
            "range": "stddev: 0.0000022453863066760536",
            "extra": "mean: 5.682818178657314 usec\nrounds: 86222"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 174812.66916108492,
            "unit": "iter/sec",
            "range": "stddev: 7.07364530536993e-7",
            "extra": "mean: 5.72040919459063 usec\nrounds: 76284"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 365756.53041916905,
            "unit": "iter/sec",
            "range": "stddev: 5.512983360333951e-7",
            "extra": "mean: 2.7340591809911556 usec\nrounds: 149254"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 186365.54007978502,
            "unit": "iter/sec",
            "range": "stddev: 7.279192353853843e-7",
            "extra": "mean: 5.365798846567287 usec\nrounds: 84617"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 182116.92606257877,
            "unit": "iter/sec",
            "range": "stddev: 7.222310829392501e-7",
            "extra": "mean: 5.490977810905843 usec\nrounds: 84546"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 132955.38714619662,
            "unit": "iter/sec",
            "range": "stddev: 8.791346098172629e-7",
            "extra": "mean: 7.521319906356322 usec\nrounds: 68767"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 3536.37458394797,
            "unit": "iter/sec",
            "range": "stddev: 0.000026616972525743633",
            "extra": "mean: 282.77547422128873 usec\nrounds: 1862"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2948.887943736387,
            "unit": "iter/sec",
            "range": "stddev: 0.000026847138438593883",
            "extra": "mean: 339.1108848757917 usec\nrounds: 1329"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 3129.930515396032,
            "unit": "iter/sec",
            "range": "stddev: 0.000013552691449513267",
            "extra": "mean: 319.4959105580877 usec\nrounds: 1487"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "nstarman@users.noreply.github.com",
            "name": "Nathaniel Starkman",
            "username": "nstarman"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "efaed048052dff3d1e1b551c9f41b5a4c3a5b80d",
          "message": "📝 docs: add a Zensical docs site and rewrite the README (#44)\n\nAdd a Diátaxis docs site built with Zensical and deployed to GitHub Pages: a landing page with runnable examples, a start section, two tutorials, fourteen how-to guides, four explanation pages, and a reference with the API, a page keyed by error message, and a glossary. The Python blocks run during the build, so each output is what the current code prints, and a broken link or a failing block fails the build.\n\nRewrite the README as a landing page with a table of what each tool fixes, a first example, a short tour, and two figures drawn from the library in light and dark.",
          "timestamp": "2026-12-09T13:21:30-05:00",
          "tree_id": "b85790a08b00c8b4d19cb9b927ade692880061a5",
          "url": "https://github.com/GalacticDynamics/jaxmore/commit/efaed048052dff3d1e1b551c9f41b5a4c3a5b80d"
        },
        "date": 1796842926357,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop",
            "value": 32.934069681114835,
            "unit": "iter/sec",
            "range": "stddev: 0.0005752952775457719",
            "extra": "mean: 30.363693575757 msec\nrounds: 33"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_scalar_loop_jit",
            "value": 109698.64434740668,
            "unit": "iter/sec",
            "range": "stddev: 0.000001429487274898457",
            "extra": "mean: 9.115882935007669 usec\nrounds: 27993"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[2000]",
            "value": 39284.65665397492,
            "unit": "iter/sec",
            "range": "stddev: 0.000003430280345467223",
            "extra": "mean: 25.45523074843566 usec\nrounds: 18505"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_large_carry_jit[128000]",
            "value": 20492.004828359768,
            "unit": "iter/sec",
            "range": "stddev: 0.000008618587528862458",
            "extra": "mean: 48.79952002627176 usec\nrounds: 10661"
          },
          {
            "name": "tests/benchmark/test_bounded_while_loop.py::test_bench_early_exit_expensive_cond_jit",
            "value": 2216.4188787451358,
            "unit": "iter/sec",
            "range": "stddev: 0.000022453355075157465",
            "extra": "mean: 451.17825406999214 usec\nrounds: 2027"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_closure",
            "value": 911.3506615051546,
            "unit": "iter/sec",
            "range": "stddev: 0.000050470353919042656",
            "extra": "mean: 1.0972724794520206 msec\nrounds: 803"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_in_carry",
            "value": 910.0778988135504,
            "unit": "iter/sec",
            "range": "stddev: 0.000050059529475967596",
            "extra": "mean: 1.0988070376213719 msec\nrounds: 824"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_optimizer_via_step_kw",
            "value": 902.9905712446764,
            "unit": "iter/sec",
            "range": "stddev: 0.00004685475528245675",
            "extra": "mean: 1.1074312754136586 msec\nrounds: 846"
          },
          {
            "name": "tests/benchmark/test_nn.py::test_bench_empty_batch_skipping",
            "value": 1492.738269831697,
            "unit": "iter/sec",
            "range": "stddev: 0.0000255500380158146",
            "extra": "mean: 669.9098028167709 usec\nrounds: 1278"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_single_positional",
            "value": 142316.0033969147,
            "unit": "iter/sec",
            "range": "stddev: 9.99166380571131e-7",
            "extra": "mean: 7.026616656814291 usec\nrounds: 54116"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_two_positionals",
            "value": 139108.854073825,
            "unit": "iter/sec",
            "range": "stddev: 0.00000129487741028462",
            "extra": "mean: 7.188615035742445 usec\nrounds: 67692"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_fast_path_with_kwonly",
            "value": 133690.1199703744,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010919668292652227",
            "extra": "mean: 7.47998431164247 usec\nrounds: 61638"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_outs_only",
            "value": 282013.51471857424,
            "unit": "iter/sec",
            "range": "stddev: 7.558254085914147e-7",
            "extra": "mean: 3.545929353768438 usec\nrounds: 104450"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_bind_free_pos_only",
            "value": 144236.77277906146,
            "unit": "iter/sec",
            "range": "stddev: 0.0000010533374333403445",
            "extra": "mean: 6.933044748108562 usec\nrounds: 66081"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_varargs_bind_free",
            "value": 141391.3519006978,
            "unit": "iter/sec",
            "range": "stddev: 0.000001054828261222463",
            "extra": "mean: 7.072568347053656 usec\nrounds: 62446"
          },
          {
            "name": "tests/benchmark/test_structured.py::test_bench_pos_only_default_omitted",
            "value": 102504.43440119145,
            "unit": "iter/sec",
            "range": "stddev: 0.0000013308640108615487",
            "extra": "mean: 9.755675506545467 usec\nrounds: 52414"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_static_path",
            "value": 2446.2329785978836,
            "unit": "iter/sec",
            "range": "stddev: 0.00002729267339003405",
            "extra": "mean: 408.79180713734536 usec\nrounds: 1317"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_kw_path",
            "value": 2193.567959329315,
            "unit": "iter/sec",
            "range": "stddev: 0.00003566700770032419",
            "extra": "mean: 455.8782853054395 usec\nrounds: 1048"
          },
          {
            "name": "tests/benchmark/test_vmap.py::test_bench_general_path",
            "value": 2379.3799617241266,
            "unit": "iter/sec",
            "range": "stddev: 0.000025844231753761766",
            "extra": "mean: 420.2775580556661 usec\nrounds: 1111"
          }
        ]
      }
    ]
  }
}