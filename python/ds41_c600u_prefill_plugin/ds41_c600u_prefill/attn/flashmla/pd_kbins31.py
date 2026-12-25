"""P12. Exact per-query loop selection for 640-pitch masked calls.
Only the launch descriptor of an already checked reader can be replaced.
No direct full tile, repair, status, alignment or alias check is changed.
"""

from .pd_kwarm31 import make, paired, plan, clone
from .pd_kjoint31 import wider
from .pd_kdepart31 import assembly as drain
from .pd_bow31 import assembly
from .pd_lane31 import validate
from functools import lru_cache
import numpy as np

DIGEST = {
    "6_128_0": [
        "dd9b4cfa452435e632d5a24ea77e5a3f4a570045e99affc6bea6cace4ecdd6aa",
        "f38415fbf009490c9c12d9a02da7f59ff6aed14da27f50b18efbb5e7740b6d1d",
    ],
    "6_128_5": [
        "62d7798c61f3d611995117dea52ed497b76bc86ef30803cd5c75cea027e3a581",
        "9d20296654f5d4e822d5ce9dc43a7bd196f969fd3133cd7d8799c924839f7c49",
    ],
    "6_256_0": [
        "cacdfaf525318152478c4641a75e70538cbc9aa8651ccf5dd8434b36c32005f8",
        "01b3d04a89d907838f39c30da61798b7e9d99a2ff4c254fa1587953b3f8fbbc6",
    ],
    "6_256_5": [
        "f33c91e1f402dc0ba36b80652b776c047d8b968917f218d22ab6e66d5a5c2a4e",
        "b4e8b8b2a2a5315cb3f1891751f8110757c88d004cb673251fd4d94b00649476",
    ],
    "6_320_0": [
        "850830d4384d7f1ecef901f28c3942356ad38613203e2c6773bc38c93c47529e",
        "5ffcaf5e45b453dd4ec9d613cfa1beeb5e75a4e641f007d4286e667b49a58e05",
    ],
    "6_320_5": [
        "3f576af26e697bda15a211ca2c385f4b16d048b7fbef31e0b22af3704b53f2db",
        "9ee9877fd363f5aebbeff842f83a0abb82c6fdfbacd3884f6b244e6dde5dabac",
    ],
    "6_448_0": [
        "e1d9fbcfb5018ccfb355b7e91e877f1456f1b7998d51df5158563611fbb2877b",
        "cebb5c06b5d228ec5d0a2eda937dd304221dad09baea5fbaa396f85bfb90a832",
    ],
    "6_448_5": [
        "469d9c1a490dfa8997c7a449b9a6f7d60fc3faa66dc95c8feb73507c789213b3",
        "f80cf16a34b58bf0af5bd586ca66e1fe93135832a81287ba3e38df93702470ca",
    ],
    "6_640_0": [
        "e92b3354abb70147d3f42ec701fa15d0903e8d7388c816ef184a7c6655222555",
        "a35ab249fcab8c8d312370b18fbe581798007dd73d36c073af3183bfb1ae6ff9",
    ],
    "6_640_5": [
        "b4f5fd1b60f76707b1e45efa0f57c1cf604d018a14928f4a77455d4a42c37a30",
        "68ec600978c8eeada38456aacc8b685facef591eaed80a651a8ba6eabe8216b2",
    ],
    "9_128_0": [
        "b864b54263704e2f826258d857f94ce9bdbd6d9a6e8f4462ef036ec969c37b38",
        "542e6443c9c959c8f7941b2d3c4e27203bfa1d3efa350493d06490c44c529bcf",
    ],
    "9_128_5": [
        "17c2097f9988b169fff08a34aec647792725a1a66ec1569a604328169a745e55",
        "97f5952866c9265ef9e2962eb41a4b8638ddee1a5365a020fb66688e781fbe25",
    ],
    "9_192_0": [
        "3d0688505a55c2fa6eb992e70dc0c4cf8d3e7bad13a04b12e243d12c4242e48c",
        "816329ffc7536f9744e00f7f610ef4241cc3c6670fcbfc9dffd76e885b3a788c",
    ],
    "9_192_5": [
        "f195e374d2082a020495ae195cc7f66232f69950125c57a6f9f35225a18fe772",
        "a8931d5c0bc835ac774f849d226aac9db1a57d91c6b3571af18134c676f23745",
    ],
    "9_256_0": [
        "e4baffc6eacafabbe745b31c97a368b408104161eef1c5ced3fe8fa51a96c30a",
        "e7f5f4579f062387cc79810d557118ab68067159b3d655cc43c76bf4653b63b3",
    ],
    "9_256_5": [
        "182708c9a432b783581631c8ba4baf7e5339cba1314a719f2c86f2a2ec19af4a",
        "c31847317e7758a3fe0a14029c9c02b5ea98a210e69afbd1f054141dba02fabf",
    ],
    "9_320_0": [
        "8ac58a4a04fda0cffc1233012da5a45e70c0c5cc0b73e9ea945fd4f36d75464f",
        "4a3d19ddcb085956edb9023eed20455620bd6b2b0f86aa6d1ce5944b2be9f691",
    ],
    "9_320_5": [
        "28ec6e3737c4ad704ea18c6118bb3d1b93f1e102270fd2d651a705196379358d",
        "a0524bb8643979ce6bb7c34bcff45635a51bd16d1e0e87c5fdfe86bbe41b7270",
    ],
    "9_384_0": [
        "88fc0d567fbe43d65493ef6a9deb8c3d409cb21be773dd749d9f7dec8f1adeb0",
        "bab0809ab0086ac42f738662893886eecdeb6625b315c39b47229fc3154a0ba4",
    ],
    "9_384_5": [
        "f2b41cd2ca204f6edf0bb199492d50cbefe109a6689d0fa93d2668960a8b27ee",
        "65fb85dfbe1c544807a9d69c315100de83cdb9cac0f0e380a4679f6a681018b9",
    ],
    "9_448_0": [
        "6364a6ccf8f6974bafbb8388923ad54b82ecf45ee58ba73206b7966ad1557e5e",
        "2956b06881fe21ded94e59eddaa91e2dd3d229d3d824b414d19edd8960c32282",
    ],
    "9_448_5": [
        "e1701bb2c4ac4d2385522e2fcc37d69c98c282595088909931e8e2ee2b82e78c",
        "2983f04baecfd8867f6b7728a5127b67f293c1c40f976c10b442be849fa415f2",
    ],
    "9_640_0": [
        "71ada9d7f46c6786a00f63182b0bdf8269f58d1c9504b5ddcacb225281329827",
        "6777c98a83ad87ebfc34ed1d5ecc42777b95cb92d48bdd600ae13f64dcdf2451",
    ],
    "9_640_5": [
        "2d5142304f9e5ac098fe6a0bcb38c3653cca10afdc88dfd9ba7de1582332948d",
        "b121d42cf991f5d45b97ad1a53c25a9ad5c097b61dce391d8116b1aedd1558cd",
    ],
}


@lru_cache(None)
def kernel(dev, levels, limit, cut):
    assert levels in (6, 9) and cut in (0, 5)
    k = "%d_%d_%d" % (levels, limit, cut)
    src = (
        assembly(levels, 2, 1, limit)
        if not cut
        else drain(dict(levels=levels, limit=limit, cut=cut, vector=False))
    )
    return validate(src, *DIGEST[k], dev)


WIDTHS = {
    k: np.array([next(v for v in bins if v >= i) for i in range(641)], dtype=np.int32)
    for k, bins in [(6, (128, 256, 320, 448, 512, 640)), (9, range(128, 641, 64))]
}


def widths(spec, n, levels):
    if type(spec.signature) is not bytes or len(spec.signature) != n * 4:
        raise ValueError("missing real count signature")
    arr = np.frombuffer(spec.signature, dtype=np.int32)
    if not (
        1 <= int(arr.min()) <= int(arr.max()) <= 640 and int(arr.sum()) == spec.useful
    ):
        raise ValueError("invalid row length histogram")
    sizes = WIDTHS[levels][arr]
    limit = int(sizes.max())
    if limit > 448:
        limit = 640
    return limit, int(sizes.sum())


def checked(op, q, spec, n, levels, limit, cut, work):
    if not (
        op.masked
        and op.plan is spec
        and op.n == n
        and op.ix.shape == (n, 1, 640)
        and op.l.shape == (n,)
        and op.l.is_contiguous()
        and op.ix.is_contiguous()
        and op.params.hint == op.params.lens == op.l.data_ptr()
        and op.params.ix == op.ix.data_ptr()
        and op.params.k == 640
        and op.params.n == n
        and len(op.launch) == 1
    ):
        raise ValueError("unexpected P reader layout")
    args = op.launch[0][2]
    if args[1:8] != (28, 1, 1, 512, 1, 1, 131072) or not spec.useful <= work <= 640 * n:
        raise ValueError("unexpected schedule footprint")
    rt, mod, fn = kernel(q.device.index, levels, limit, cut)
    op.launch = [(rt, rt.mcModuleLaunchKernel, (fn,) + args[1:])]
    spec.kind = "rows%d_%d_%d" % (levels, limit, cut)
    spec.padded = work
    return op


baseline = clone(plan, make=lambda pair, read: read)(1, 1)


def study(levels, cut):
    def read(b, q, s, v, spec, nc, stream, mask):
        n = len(q)
        if not (256 < n <= 2048 and mask and spec is not None and len(spec.slabs) == 1):
            return baseline(b, q, s, v, spec, nc, stream, mask)
        op = wider(b, q, s, v, spec, nc, stream, mask)
        if not op.masked:
            return op
        limit, work = widths(spec, n, levels)
        return checked(op, q, spec, n, levels, limit, cut, work)

    return make(paired, read)


small = study(6, 0)
short = study(6, 5)
dense = study(9, 0)
drain9 = study(9, 5)
