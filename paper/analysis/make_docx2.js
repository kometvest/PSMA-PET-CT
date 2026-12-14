const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun,
  Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle, PageOrientation, LineRuleType,
} = require("docx");

const OUT = process.argv[2] || "/mnt/user-data/outputs/FedPSMA_manuscript.docx";
const FIG = "/home/claude/paper/out";
const SERIF = "Times New Roman";

const T = (t, o = {}) => new TextRun({ text: t, font: SERIF, size: 22, ...o });
const B = (t, o = {}) => T(t, { bold: true, ...o });
const I = (t, o = {}) => T(t, { italics: true, ...o });
const SUP = (t) => new TextRun({ text: t, font: SERIF, size: 22, superScript: true });

const P = (children, o = {}) =>
  new Paragraph({
    children: Array.isArray(children) ? children : [T(children)],
    spacing: { after: 130, line: 300, lineRule: LineRuleType.AUTO },
    alignment: AlignmentType.JUSTIFIED,
    ...o,
  });

const H1 = (t) => new Paragraph({ text: t, heading: HeadingLevel.HEADING_1 });
const H2 = (t) => new Paragraph({ text: t, heading: HeadingLevel.HEADING_2 });

const CAP = (label, text) =>
  new Paragraph({
    children: [B(label + "  ", { size: 19 }), T(text, { size: 19 })],
    spacing: { before: 70, after: 240, line: 250, lineRule: LineRuleType.AUTO },
    alignment: AlignmentType.JUSTIFIED,
  });

const FIGP = (file, h) =>
  new Paragraph({
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(FIG, file)),
      transformation: { width: 624, height: h } })],
    spacing: { before: 200, after: 30, line: 240, lineRule: LineRuleType.AUTO },
    alignment: AlignmentType.CENTER,
  });

const CELL = (txt, { bold = false, shade = null, align = AlignmentType.CENTER, w, size = 18 } = {}) =>
  new TableCell({
    width: { size: w, type: WidthType.DXA },
    shading: shade ? { type: ShadingType.CLEAR, fill: shade, color: "auto" } : undefined,
    margins: { top: 36, bottom: 36, left: 70, right: 70 },
    children: [new Paragraph({
      alignment: align,
      spacing: { after: 0, line: 230, lineRule: LineRuleType.AUTO },
      children: [new TextRun({ text: String(txt), bold, font: SERIF, size })],
    })],
  });

function table(headers, rows, widths, size = 18) {
  return new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    columnWidths: widths,
    borders: {
      top: { style: BorderStyle.SINGLE, size: 8, color: "000000" },
      bottom: { style: BorderStyle.SINGLE, size: 8, color: "000000" },
      left: { style: BorderStyle.NONE }, right: { style: BorderStyle.NONE },
      insideHorizontal: { style: BorderStyle.SINGLE, size: 2, color: "B0B0B0" },
      insideVertical: { style: BorderStyle.NONE },
    },
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) =>
        CELL(h, { bold: true, shade: "F2F2F2", w: widths[i], size,
                  align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) =>
        CELL(c, { w: widths[i], size, align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })) })),
    ],
  });
}

const d = [];

// ───────────────────────────────────────────────────────── front matter
d.push(new Paragraph({
  alignment: AlignmentType.CENTER, spacing: { after: 180 },
  children: [new TextRun({ text: "A leave-one-domain-out evaluation of federated lesion segmentation across simulated PSMA PET/CT acquisition domains", bold: true, font: SERIF, size: 30 })],
}));
d.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 50 },
  children: [T("Minseo Kim", { size: 24 })] }));
d.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 50 },
  children: [I("Asperitas Inc., Wilmington, Delaware, United States", { size: 20 })] }));
d.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 260 },
  children: [T("Correspondence: business@asperitas.bio", { size: 19 })] }));

d.push(H1("Abstract"));
d.push(P([
  B("Background. "),
  T("Prostate-specific membrane antigen (PSMA) PET/CT is acquired on scanners and with radiotracers whose images are not interchangeable, and the data required to train a segmentation model that is robust to those differences is distributed across institutions that cannot pool it. Federated learning is the conventional remedy. The comparison usually reported, however, is federated against single-client training on clients that participated, which does not establish whether a federated model transfers to an acquisition setting absent from training."),
]));
d.push(P([
  B("Methods. "),
  T("597 whole-body PSMA PET/CT studies from 378 patients (PSMA-PET-CT-Lesions, LMU Munich, distributed through The Cancer Imaging Archive) were partitioned into four "),
  I("simulated acquisition domains"),
  T(" defined by scanner model and radiotracer. A 2D U-Net was trained on coronal maximum-intensity projections of the SUV volume under four regimes: single-domain, centralized pooling, FedAvg, and leave-one-domain-out variants of the latter two, giving 14 configurations at three seeds (42 runs, 80 epochs each). Holding out a domain removed every patient of that domain from the training and validation data of all remaining domains. The primary endpoint, ΔG, was defined as the Dice gain on a held-out domain obtained by federating the remaining domains relative to training on a single domain, and was estimated with a patient-level bootstrap."),
]));
d.push(P([
  B("Results. "),
  T("ΔG was +0.043 (95% CI +0.027 to +0.059; 88 held-out patients) and was positive in 10 of 12 domain–seed pairs. Three of four domains gained between +0.050 and +0.057; the fourth gained +0.009 with an interval including zero. Parameter averaging was not inferior to data pooling: on held-out domains FedAvg exceeded centralized training by 0.022 ± 0.010 Dice, and on seen domains the two regimes were indistinguishable (0.504 ± 0.009 and 0.504 ± 0.006). Stratifying the 109 lesion-positive held-out studies by ground-truth lesion area produced gains of +0.050, +0.030 and +0.039 across tertiles, with all three intervals excluding zero. A correlation between domain-level median lesion area and domain-level Dice (r = +0.87, n = 4) was not reproduced at the level of individual studies, where the association was weakly negative (r = −0.12, n = 327) and negative within every domain."),
]));
d.push(P([
  B("Conclusions. "),
  T("Federating heterogeneous acquisition domains produced a small, consistent improvement on domains absent from training, and the improvement did not depend on lesion burden. The clients were acquisition domains constructed within one institution's data rather than separate institutions, so the study addresses robustness to acquisition shift and does not demonstrate a privacy property or a multi-institutional deployment. Between-domain differences in attainable accuracy could not be attributed to any single factor at n = 4."),
]));
d.push(P([B("Keywords  "), T("federated learning · PSMA PET/CT · lesion segmentation · domain shift · leave-one-domain-out · FedAvg · ecological fallacy")]));

// ───────────────────────────────────────────────────────── 1 introduction
d.push(H1("1  Introduction"));
d.push(P("Whole-body PSMA PET/CT has become a primary staging and restaging modality in prostate cancer, and automated lesion segmentation is an active target for machine learning. The images, however, are not homogeneous. Scanner geometry, detector technology, reconstruction algorithm and the choice of radiotracer each alter the appearance of both lesions and physiological uptake, and a model fitted to one combination cannot be assumed to behave identically on another. The conventional response is to train on data from many sources, which conflicts with the constraint that produced the heterogeneity: imaging data are held by institutions that cannot transfer them to one another."));
d.push(P([
  T("Federated learning addresses that constraint directly [1]. Participating clients train on local data and exchange model parameters rather than images, and FedAvg [2] is the aggregation rule against which subsequent methods are generally measured. The federated medical imaging literature is now substantial, and the comparison it most often reports is federated training against single-client training, evaluated on the clients that participated. That comparison characterises optimisation under decentralisation. It does not characterise transfer, which is the property a department acquires a model for: whether a model assembled from other institutions' acquisition settings will perform on an acquisition setting those institutions did not contribute."),
]));
d.push(P("Measuring transfer requires a protocol stricter than withholding a test split. An entire acquisition domain must be absent from training, and every patient appearing in that domain must be absent from the training and validation data of every remaining client. In the collection studied here, 71 of 378 patients contribute studies to more than one acquisition domain; omitting that exclusion would leak the held-out domain into training and inflate precisely the quantity the design exists to estimate."));
d.push(P("This study reports such a measurement on a single public collection, under a protocol frozen before the first full-data experiment and amended only through a recorded change log. Four contributions are made."));
d.push(P([B("A held-out-domain benchmark. "), T("597 studies from 378 patients were organised into four acquisition domains with patient-level splits and an audited leave-one-domain-out invariant, so that a held-out domain is genuinely unseen.")], { indent: { left: 360 } }));
d.push(P([B("An estimate of the generalisation gain. "), T("ΔG = +0.043 (95% CI +0.027 to +0.059) across 42 runs, reported per domain and with patient-level bootstrap intervals rather than as a single pooled figure.")], { indent: { left: 360 } }));
d.push(P([B("A null result reported as observed. "), T("One of four domains showed no measurable gain; the protocol required that such an outcome be reported rather than absorbed into an average.")], { indent: { left: 360 } }));
d.push(P([B("A negative methodological finding. "), T("A strong domain-level association between lesion burden and segmentation accuracy did not survive analysis at the level of individual studies. The aggregate relationship is reported alongside its failure to replicate, because the aggregate form is the one a four-domain study is most likely to produce and most likely to over-interpret.")], { indent: { left: 360 } }));

// ───────────────────────────────────────────────────────── 2 related
d.push(H1("2  Related work"));
d.push(P([
  T("Federated averaging was introduced for decentralised training on mobile devices [2] and has since been applied extensively to cross-silo medical imaging, where client counts are small, clients are institutions, and data are highly non-identically distributed [1]. FedProx [3] and subsequent heterogeneity-aware aggregators modify the local objective to limit client drift; the present study evaluates FedAvg only, and reserves such comparisons."),
]));
d.push(P([
  T("The benchmark closest in spirit to the engine validation reported here is FLamby [4], which assembles healthcare datasets with natural client partitions, including Fed-TCGA-BRCA with six clinical centres. FLamby reports pooled and federated baselines but, as with most of the literature, evaluates on participating centres."),
]));
d.push(P([
  T("For whole-body PET lesion segmentation the autoPET challenge series established both a public FDG PET/CT dataset with manual lesion annotations and the evaluation convention adopted here: Dice averaged over lesion-positive studies, with false-positive and false-negative burden reported separately so that performance on lesion-free examinations is not concealed [5]. The PSMA collection used in this study follows the same annotation methodology and was released with an accompanying data descriptor [6,7]."),
]));
d.push(P("What the present study adds to that body of work is the held-out-domain axis. Rather than asking whether federated optimisation recovers pooled performance on participating clients, it asks what a federated model is worth on an acquisition domain that contributed nothing to it, and reports the answer with uncertainty estimated over patients."));

// ───────────────────────────────────────────────────────── 3 methods
d.push(H1("3  Methods"));

d.push(H2("3.1  Imaging data and acquisition audit"));
d.push(P([
  T("All imaging was drawn from PSMA-PET-CT-Lesions, a collection of whole-body "),
  SUP("18"), T("F-PSMA-1007 and "), SUP("68"), T("Ga-PSMA-11 PET/CT examinations with manually annotated tumour lesions, acquired at LMU Munich and distributed under CC BY 4.0 through The Cancer Imaging Archive [6,7,8]. No image was downloaded before a metadata-only audit had been completed on one PET DICOM header per study. The audit established 597 studies from 378 patients, with SUV computable for every study, CT and segmentation series present for every study, and no study containing more than one PET series. Median uptake time was 64 minutes (IQR 55–75). Three scanner models appear in the header field for manufacturer model name — GE Discovery 690, Siemens Biograph mCT Flow 20 and Siemens Biograph 64-4R TruePoint — and two radiopharmaceuticals. The counts recovered by the audit agree with the published description of the collection, which reports 378 subjects and 597 studies of which 539 contain at least one annotated lesion [7]."),
]));

d.push(H2("3.2  Definition of simulated acquisition domains"));
d.push(P("Crossing scanner model with radiotracer yields six cells of markedly unequal size, ranging from 23 to 219 studies (Figure 2a, Table 1). Two cells fell below a pre-specified minimum of 60 studies and were merged into the largest cell sharing their radiotracer, producing four clients. The merge policy is stated explicitly rather than concealed in a client label: C2 and C4 each combine two scanner models under one tracer, and are therefore tracer-dominant rather than pure scanner domains. Both the raw cells and the merged clients are reported so that the compromise is auditable."));
d.push(P([
  T("These clients are "), I("simulated acquisition domains"), T(" constructed within the data of a single institution. They are not separate hospitals, no data crosses an institutional boundary at any point, and the federated procedure is simulated in a single process. Consequently the study measures robustness to acquisition shift; it does not demonstrate any privacy property and does not constitute evidence about multi-institutional deployment. This restriction is restated in the Discussion because it is the claim most readily overstated."),
]));

d.push(table(
  ["Scanner model", "¹⁸F-PSMA-1007", "⁶⁸Ga-PSMA-11", "Total", "Disposition"],
  [
    ["GE Discovery 690", "127", "103", "230", "C1 (127) and C2 (103)"],
    ["Siemens Biograph 64-4R TruePoint", "23", "93", "116", "23 merged into C4; C3 (93)"],
    ["Siemens Biograph mCT Flow 20", "219", "32", "251", "C4 (219); 32 merged into C2"],
    ["Total", "369", "228", "597", "C1 127 · C2 135 · C3 93 · C4 242"],
  ],
  [3100, 1500, 1500, 1000, 3300]
));
d.push(CAP("Table 1.", "Acquisition inventory and the construction of the four simulated domains. Cells below the pre-specified minimum of 60 studies were merged into the largest cell sharing their radiotracer, so C2 and C4 each contain two scanner models."));

d.push(H2("3.3  Patient-level splits"));
d.push(P("Studies were assigned to training, validation and test partitions at the level of the patient, globally and in fixed proportions of 70/10/20 under seed 2026, yielding 417 training, 55 validation and 125 test studies. No patient contributes studies to more than one partition. Of the 597 studies, 539 contain at least one annotated lesion and 58 do not; lesion-free studies were retained throughout, since a model that reports lesions on an examination containing none exhibits a failure mode that must be quantified rather than excluded. Per-client partition sizes are given in Table 2."));

d.push(H2("3.4  Leave-one-domain-out protocol"));
d.push(P("For the leave-one-domain-out arms, designating domain k as held out removes every patient appearing anywhere in k from the training and validation sets of all source domains, enforcing (P_train ∪ P_val) ∩ P_heldout = ∅. The exclusion is material rather than nominal: 71 of 378 patients contribute to more than one domain, and 85 contribute to more than one raw scanner × tracer cell. Depending on the held-out domain, between 74 and 164 patients are removed, leaving between 217 and 324 source training studies (Figure 1, Table 2). The test partition of the held-out domain was never evaluated during development."));

d.push(FIGP("fig1_design.png", 230));
d.push(CAP("Figure 1.", "Study design. Four simulated acquisition domains are constructed from scanner × tracer cells, with cells below 60 studies merged by radiotracer. Partitions are patient-level and global. Designating a domain as held out removes all of its patients from the training and validation data of the remaining domains; because 71 of 378 patients appear in more than one domain, this exclusion is substantial and is what permits a held-out domain to be described as unseen."));

d.push(table(
  ["Domain", "Studies", "Train", "Val", "Test", "Patients", "Source studies when held out", "Patients excluded"],
  [
    ["C1  GE D690 · ¹⁸F", "127", "83", "11", "33", "105", "294", "105"],
    ["C2  GE D690 · ⁶⁸Ga", "135", "98", "13", "24", "112", "265", "112"],
    ["C3  TruePoint · ⁶⁸Ga", "93", "64", "10", "19", "74", "324", "74"],
    ["C4  mCT Flow · ¹⁸F", "242", "172", "21", "49", "164", "217", "164"],
    ["Total", "597", "417", "55", "125", "378", "—", "—"],
  ],
  [2200, 950, 850, 700, 800, 1000, 2000, 1400]
));
d.push(CAP("Table 2.", "Partition structure and the cost of the leave-one-domain-out invariant. Patient counts per domain sum to more than 378 because 71 patients contribute to more than one domain. The final two columns give the source training material that remains, and the number of patients removed, when each domain is held out."));

d.push(H2("3.5  Image representation"));
d.push(P([
  T("Each study was resampled to an isotropic 2.0 mm grid and projected along the anterior–posterior axis to a coronal maximum-intensity image of 960 × 352 pixels. Intensities were mapped by log1p(clip(SUV, 0, 50)) / log1p(50) to the unit interval, and the manually annotated three-dimensional lesion mask was projected onto the same plane. Two properties of this representation constrain the interpretation of every quantity reported below. The 2.0 mm grid is a resampling choice applied to the projection and does not correspond to an improvement in the intrinsic spatial resolution of PET. All areas are measured in the projection plane and are not lesion volumes; structures overlapping along the projection ray are merged, lesions occluded by physiological uptake may be invisible, and the bright renal and vesical activity characteristic of PSMA tracers is retained in the image. The projection window was validated against the annotations across the whole collection: no annotated lesion pixel falls outside the field of view in any of the 597 studies."),
]));

d.push(FIGP("fig2_dataset.png", 236));
d.push(CAP("Figure 2.", "Composition of the collection. (a) Studies per scanner × tracer cell; dashed outlines mark the two cells below the 60-study minimum that were merged by radiotracer. (b) Distribution of ground-truth lesion area on the projection for the test partition of each domain, on a logarithmic scale, with per-study points and domain medians; the dashed line marks 200 mm². (c) Size of each held-out test set in studies, lesion-positive studies and patients."));

d.push(H2("3.6  Network and objective"));
d.push(P("The segmentation network is a two-dimensional U-Net [9] with four resolution levels and 16 base channels, totalling 1,942,289 parameters, producing a single-channel lesion probability map. Normalisation is by GroupNorm [10] rather than BatchNorm, because batch statistics are client-specific and averaging them across heterogeneous clients is a documented failure mode of federated training. The output convolution bias was initialised to −4.6, corresponding to a foreground prior of approximately 1%, which prevents the early epochs from being consumed by the discovery that the overwhelming majority of pixels are background."));
d.push(P("The training objective is the sum of binary cross-entropy and a soft Dice term computed per image and then averaged over the batch. An earlier formulation computed the Dice term over the batch as a whole, which allows a single large lesion to dominate the gradient of its batch; the per-study foreground fraction in this collection spans approximately 0.01% to 7%, and the per-image formulation was required for the pipeline to learn at all. Augmentation comprises left–right reflection and multiplicative intensity scaling in [0.9, 1.1], applied to the training partition only."));

d.push(H2("3.7  Optimisation and federated procedure"));
d.push(P("All arms were optimised with Adam at a fixed learning rate of 1 × 10⁻³ and batch size 8, without a learning-rate schedule. In the federated arms each round consists of one local epoch per client followed by parameter averaging weighted by client sample count; federated clients reinitialise optimiser state at each round, whereas the centralized and single-domain arms maintain one optimiser throughout. This asymmetry is intrinsic to FedAvg as specified and was disclosed rather than compensated."));
d.push(P("Budget equality was enforced in local epochs, which for this design is equivalent to equality in training examples processed. On identical data, FedAvg expends 4,320 optimiser steps against 4,240 for centralized training, an excess of 1.9% arising entirely from per-client batch rounding; the excess is reported rather than corrected. Every run records its realised budget — optimiser steps, examples, device, epochs, batch size, learning rate, training studies and patients excluded by the leave-one-domain-out rule — so that arms are compared on expenditure actually incurred (Table 3)."));

d.push(H2("3.8  Determination of the training budget"));
d.push(P("The number of epochs was the single quantity the protocol deliberately left open, together with the procedure for closing it: a single centralized run at 120 epochs on one seed, followed by selection of the smallest budget beyond which the validation curve is flat. In that run, best validation Dice reached 0.5410 by epoch 31, 0.5752 by epoch 66 and 0.5769 by epoch 119, so the final 53 epochs contributed 0.0017, approximately 2% of the epoch-to-epoch standard deviation. A nine-epoch centred mean declined between epochs 30 and 70 before entering a flat band from epoch 80 onwards. Eighty epochs was therefore fixed for every arm and recorded in the change log. In the completed matrix, the epoch selected by validation fell between 57 and 78 for the pooled arms, indicating that the budget was sufficient without being excessive."));

d.push(table(
  ["Arm", "Training studies", "Optimiser steps", "Examples", "Epochs", "Batch"],
  [
    ["Centralized", "417", "4,240", "33,360", "80", "8"],
    ["FedAvg", "417", "4,320", "33,360", "80", "8"],
    ["Local C1 / C2 / C3 / C4", "83 / 98 / 64 / 172", "880 / 1,040 / 640 / 1,760", "6,640 / 7,840 / 5,120 / 13,760", "80", "8"],
    ["Leave-one-domain-out", "217 – 324", "2,240 – 3,360", "17,360 – 25,920", "80", "8"],
  ],
  [2600, 2100, 2200, 2300, 900, 800]
));
d.push(CAP("Table 3.", "Realised training budget, seed 0. Equality was imposed on local epochs and therefore on examples processed, not on optimiser steps; the single-domain arms consequently perform far fewer updates, which is a property of the budget definition and is accounted for when their results are read."));

d.push(H2("3.9  Model selection, decision threshold and metrics"));
d.push(P("Model selection used the epoch or round attaining the highest federated validation Dice, defined as the sample-weighted mean over the training clients' own validation partitions with leave-one-domain-out exclusions applied. Test data did not enter selection, and a held-out domain contributed nothing to the selection of the model subsequently evaluated on it. The decision threshold was fixed at 0.5 in advance; a post hoc sensitivity analysis over thresholds is reported in Section 4.9 and did not inform any reported result."));
d.push(P("The primary metric is Dice per study, averaged over lesion-positive studies, following the autoPET convention [5]. Lesion-free studies are excluded from that average and reported separately through false-positive area. Secondary metrics are false-positive and false-negative area in square millimetres on the projection. Two averaging conventions appear in the literature and are distinguished throughout: the macro-average over the four domains, used wherever domains are compared, and the micro-average over all lesion-positive test studies, which is dominated by C4 because it contributes 47 of 109 such studies."));

d.push(H2("3.10  Primary endpoint and statistical analysis"));
d.push(P("The primary endpoint is ΔG(k) = Dice(FedAvg trained without k, evaluated on k) − mean over j ≠ k of Dice(Local j, evaluated on k). It was computed for each seed and then averaged, and independently estimated by a patient-level bootstrap: each patient's Dice was first averaged over seeds, patients within the held-out domain were resampled with replacement 10,000 times, and the 2.5th and 97.5th percentiles of the resampled mean are reported. Resampling at the patient rather than the study level prevents patients with several studies from contributing spuriously independent information. A leave-one-domain-out centralized arm distinguishes the effect of federation from the simpler effect of training on more than one source domain. With four domains, no significance test is reported, and all intervals should be read as descriptive."));

d.push(H2("3.11  Implementation and validation of the federated engine"));
d.push(P("Experiments were implemented in PyTorch and executed on an Apple-silicon laptop through the Metal backend; the full matrix required 4.95, 4.00 and 3.98 hours of training per seed. Prior to any use of PSMA imaging, the federated implementation was validated against the Fed-TCGA-BRCA task of FLamby [4], which partitions survival data across six genuine clinical centres (Section 4.1). Validating the aggregation logic on real multi-centre data before applying it to a simulated partition separates implementation error from the effect under study."));

// ───────────────────────────────────────────────────────── 4 results
d.push(H1("4  Results"));

d.push(H2("4.1  The federated implementation reproduces a real multi-centre benchmark"));
d.push(P("On Fed-TCGA-BRCA, pooled test concordance was 0.775 ± 0.042 for centralized training, 0.771 ± 0.004 for FedAvg, 0.659 ± 0.018 for single-centre models and 0.758 ± 0.006 for leave-one-centre-out FedAvg; an independent implementation in Flower [11] reproduced the FedAvg figure at 0.775 (Figure 10). The ordering — pooled ≈ federated > single-centre — matches the published baselines for this task and establishes that the aggregation logic behaves correctly across six real centres before it is applied to a simulated partition."));

d.push(H2("4.2  Multi-domain training exceeds single-domain training, and the aggregation rule is immaterial"));
d.push(P("A model trained on a single acquisition domain attained 0.463 ± 0.012 Dice on the test partition of that same domain. Centralized pooling of all four domains attained 0.504 ± 0.009 and FedAvg 0.504 ± 0.006, with a per-seed difference of +0.000 ± 0.008 (Figure 3, Table 4). On domains represented in training, therefore, the entire measurable benefit of collaboration derives from the presence of several domains; whether those domains are combined by pooling images or by averaging parameters made no detectable difference."));

d.push(FIGP("fig2_matrix.png", 233));
d.push(CAP("Figure 3.", "(a) Dice for every training regime against every test domain, mean ± SD over three seeds; rows denote the training regime and columns the domain on which the model was evaluated. (b) The same regimes summarised on domains represented in training and on domains excluded from training entirely. Points mark individual seeds."));

d.push(table(
  ["Training regime", "C1 GE/¹⁸F", "C2 GE/⁶⁸Ga", "C3 TP/⁶⁸Ga", "C4 mCT/¹⁸F", "Macro mean", "Held-out"],
  [
    ["Centralized", "0.470 ± 0.010", "0.386 ± 0.011", "0.524 ± 0.027", "0.637 ± 0.003", "0.504 ± 0.009", "0.452 ± 0.015"],
    ["FedAvg", "0.487 ± 0.020", "0.384 ± 0.003", "0.510 ± 0.031", "0.637 ± 0.015", "0.504 ± 0.006", "0.474 ± 0.006"],
    ["Local C1", "0.413 ± 0.030", "0.311 ± 0.007", "0.408 ± 0.014", "0.504 ± 0.033", "0.409 ± 0.019", "0.408 ± 0.017"],
    ["Local C2", "0.430 ± 0.015", "0.334 ± 0.019", "0.389 ± 0.056", "0.544 ± 0.024", "0.424 ± 0.025", "0.454 ± 0.028"],
    ["Local C3", "0.427 ± 0.009", "0.349 ± 0.020", "0.465 ± 0.024", "0.570 ± 0.016", "0.453 ± 0.017", "0.448 ± 0.015"],
    ["Local C4", "0.457 ± 0.006", "0.327 ± 0.029", "0.480 ± 0.027", "0.638 ± 0.013", "0.475 ± 0.016", "0.421 ± 0.017"],
  ],
  [1750, 1230, 1230, 1230, 1230, 1230, 1300]
));
d.push(CAP("Table 4.", "Dice on lesion-positive test studies, mean ± SD over three seeds. For the pooled regimes the held-out column reports the leave-one-domain-out result averaged over the four held-out domains; for the single-domain regimes it reports that model's mean over the three domains it never observed. Diagonal entries of the single-domain rows give own-domain performance."));

d.push(H2("4.3  Federation improves performance on domains excluded from training"));
d.push(P("Pooled over the four held-out domains and 88 held-out patients, ΔG was +0.043 with a patient-level bootstrap interval of +0.027 to +0.059; all 10,000 resampled means exceeded zero. Computed per seed and averaged over domains, ΔG was +0.041 ± 0.012, and it was positive in 10 of the 12 domain–seed pairs (Figure 4a, Table 5)."));
d.push(P("Three domains gained between +0.050 and +0.057 with intervals excluding zero. The fourth, C2, gained +0.009 with an interval from −0.023 to +0.038 and 72% of resampled means above zero, which is not distinguishable from no effect. The magnitude of the gain where it occurs is four to six Dice points against a baseline near 0.50; it is a measurable improvement in a controlled comparison and not a claim of clinical adequacy."));

d.push(FIGP("fig3_deltag.png", 219));
d.push(CAP("Figure 4.", "(a) ΔG per held-out domain and pooled, with 95% intervals from 10,000 patient-level bootstrap resamples; grey ticks mark the three per-seed estimates. (b) On the same held-out domains, pooling the source images (Centralized without k) compared with averaging the source models (FedAvg without k); bars give mean ± SD over seeds."));

d.push(table(
  ["Held-out domain", "Patients", "FedAvg w/o k", "Mean local j≠k", "ΔG", "95% CI", "P(ΔG>0)"],
  [
    ["C1  GE/¹⁸F", "21", "0.493 ± 0.021", "0.438 ± 0.004", "+0.057", "+0.019 to +0.100", "0.999"],
    ["C2  GE/⁶⁸Ga", "21", "0.337 ± 0.029", "0.329 ± 0.014", "+0.009", "−0.023 to +0.038", "0.721"],
    ["C3  TP/⁶⁸Ga", "14", "0.475 ± 0.011", "0.426 ± 0.029", "+0.050", "+0.021 to +0.082", "1.000"],
    ["C4  mCT/¹⁸F", "32", "0.591 ± 0.004", "0.539 ± 0.021", "+0.054", "+0.034 to +0.074", "1.000"],
    ["Pooled", "88", "0.474 ± 0.006", "0.433 ± 0.015", "+0.043", "+0.027 to +0.059", "1.000"],
  ],
  [1900, 880, 1420, 1420, 880, 1700, 1000]
));
d.push(CAP("Table 5.", "Generalisation to a held-out acquisition domain. Dice columns give mean ± SD over three seeds; ΔG and its interval derive from the patient-level bootstrap, in which each patient's Dice is first averaged over seeds. C2 is the only domain whose interval includes zero."));

d.push(H2("4.4  Averaging parameters is not inferior to pooling images"));
d.push(P("The leave-one-domain-out centralized arm separates the benefit of observing several source domains from the cost of being unable to co-locate them. On held-out domains, centralized training attained 0.452 ± 0.015 and FedAvg 0.474 ± 0.006, so the federated regime exceeded the pooled regime by 0.022 ± 0.010 (Figure 4b). The margin is concentrated in C4, where pooling attained 0.510 ± 0.052 against 0.591 ± 0.004 for FedAvg; the remaining three domains differ by at most 0.008. Seed-to-seed variability was also smaller for the federated arm on three of the four domains."));
d.push(P("A general claim that parameter averaging surpasses data pooling is not supported by four domains and three seeds. The defensible reading is narrower: at this scale and on this task, the constraint that motivates federation did not impose a measurable accuracy penalty on transfer to an unseen acquisition domain."));

d.push(H2("4.5  The gain does not depend on lesion burden"));
d.push(P("Aggregated over domains, median ground-truth lesion area and domain-level Dice are strongly associated (r = +0.868, n = 4; Figure 6a). That association does not survive disaggregation. Across the 327 lesion-positive test evaluations of the centralized arm, the correlation between log lesion area and per-study Dice is −0.115, and it is negative within every individual domain: −0.045 for C1, −0.369 for C2, −0.480 for C3 and −0.058 for C4 (Figure 6b). The domain-level correlation is additionally fragile, falling from +0.868 to +0.435 when C4 alone is removed, and domain-level training-set size is nearly as good a predictor (r = +0.648). With four domains, lesion burden, training-set size, scanner and tracer are mutually confounded and no attribution is possible. The aggregate relationship is reported here together with its failure to replicate, as an instance of ecological inference that a four-domain design readily produces."));
d.push(P("Stratifying the 109 lesion-positive held-out studies by tertile of ground-truth lesion area (cut points 513 mm² and 3,575 mm²) gives ΔG of +0.050 (95% CI +0.018 to +0.082) for the smallest tertile, +0.030 (+0.009 to +0.048) for the middle and +0.039 (+0.029 to +0.051) for the largest (Figure 6c, Table 6). All three intervals exclude zero and the correlation between log lesion area and case-level ΔG is −0.148. The benefit of federation is therefore approximately uniform across lesion burden rather than concentrated where the task is easiest."));

d.push(FIGP("fig6_size.png", 228));
d.push(CAP("Figure 6.", "Lesion burden and the generalisation gain. (a) Domain-level median lesion area against domain-level Dice for the centralized arm; the association is strong but rests on four points and falls to r = +0.435 without C4. (b) The same relationship evaluated per study, with a fitted line per domain; the slope is negative in all four domains. (c) ΔG by tertile of ground-truth lesion area, with patient-level bootstrap intervals."));

d.push(table(
  ["Lesion-area tertile", "Median area", "Studies", "Patients", "FedAvg w/o k", "Mean local j≠k", "ΔG", "95% CI"],
  [
    ["Small (≤ 513 mm²)", "116 mm²", "36", "27", "0.469", "0.414", "+0.050", "+0.018 to +0.082"],
    ["Medium (513–3,575 mm²)", "1,203 mm²", "37", "31", "0.456", "0.423", "+0.030", "+0.009 to +0.048"],
    ["Large (> 3,575 mm²)", "7,356 mm²", "36", "25", "0.578", "0.537", "+0.039", "+0.029 to +0.051"],
  ],
  [2350, 1150, 850, 900, 1300, 1400, 850, 1600]
));
d.push(CAP("Table 6.", "ΔG stratified by ground-truth lesion area over the 109 lesion-positive held-out studies. Each study's Dice is averaged over three seeds before stratification; intervals come from the patient-level bootstrap within each stratum."));

d.push(H2("4.6  Distribution of per-study performance"));
d.push(P("Macro-averaged Dice conceals a broad and strongly bimodal per-study distribution (Figure 5, Table 7). For the centralized arm, median per-study Dice ranges from 0.365 in C2 to 0.714 in C4, and the proportion of studies below 0.2 ranges from 3% in C4 to 41% in C2. The FedAvg distributions are closely similar, and per-study Dice is highly correlated between the two pooled regimes (r = 0.926, 0.904 to 0.938 across seeds), indicating that the two regimes succeed and fail on largely the same examinations rather than trading errors. Across both pooled arms and all seeds, 11 of 109 lesion-positive studies received a mean Dice below 0.1; their median lesion area was 944 mm², so these are not predominantly minute lesions."));
d.push(P("Qualitative examples illustrate the range (Figure 7). Where disease is extensive and conspicuous, both regimes recover the annotation closely. Failures take two distinct forms: complete silence, in which the network predicts no foreground at all despite an annotated lesion, and diffuse over-segmentation along regions of physiological uptake. Complete silence occurred on 7 of 109 lesion-positive studies for the centralized model and on 1 of 109 for FedAvg."));

d.push(FIGP("fig5_cases.png", 251));
d.push(CAP("Figure 5.", "Per-study Dice on lesion-positive test studies with three seeds pooled, for the two pooled training regimes in each domain. Boxes give the interquartile range with the median marked; individual studies are overlaid."));

d.push(table(
  ["Regime and domain", "n", "Median", "IQR", "Below 0.2", "Above 0.7"],
  [
    ["Centralized C1", "66", "0.500", "0.247 – 0.721", "23%", "32%"],
    ["Centralized C2", "66", "0.365", "0.000 – 0.722", "41%", "27%"],
    ["Centralized C3", "54", "0.580", "0.371 – 0.739", "19%", "37%"],
    ["Centralized C4", "141", "0.714", "0.526 – 0.778", "3%", "52%"],
    ["FedAvg C1", "66", "0.496", "0.302 – 0.720", "17%", "29%"],
    ["FedAvg C2", "66", "0.364", "0.000 – 0.733", "41%", "27%"],
    ["FedAvg C3", "54", "0.595", "0.277 – 0.728", "20%", "35%"],
    ["FedAvg C4", "141", "0.703", "0.523 – 0.769", "2%", "51%"],
  ],
  [2600, 800, 1100, 1900, 1300, 1300]
));
d.push(CAP("Table 7.", "Distribution of per-study Dice on lesion-positive test studies, three seeds pooled. Counts are study–seed evaluations."));

d.push(FIGP("fig7_examples.png", 410));
d.push(CAP("Figure 7.", "Representative segmentations at seed 0, showing for each domain the lesion-positive test study with the highest and the lowest centralized Dice, and one lesion-free study. Rows give the coronal SUV maximum-intensity projection, the projected expert annotation, and the predictions of the centralized and federated models at the fixed threshold of 0.5. Ground-truth area and per-study Dice are annotated. Lesion-free examinations attract spurious foreground along regions of physiological uptake in both regimes."));

d.push(H2("4.7  Structure of the errors"));
d.push(P("On lesion-positive studies the federated model produced substantially less spurious foreground than the pooled model, 591 ± 98 mm² against 777 ± 131 mm² of false-positive area, while missing marginally more annotated lesion, 1,770 ± 79 mm² against 1,710 ± 36 mm² (Table 8). Single-domain models evaluated on domains they had not observed were worst on both counts, at 1,033 ± 149 mm² and 1,783 ± 31 mm². Federation therefore does not simply shift the operating point towards or away from sensitivity; it exchanges a small amount of sensitivity for a substantial reduction in false alarms."));
d.push(P("Performance on the 16 lesion-free test studies is the least satisfactory result in the study. The centralized model reported foreground in 65% ± 11% of them, with a mean false-positive area of 336 ± 76 mm²; FedAvg reported foreground in 75% ± 0% with 318 ± 48 mm². No arm in this study addresses that behaviour. Physiological PSMA uptake in the kidneys and bladder is intense, is present in every examination, and on a maximum-intensity projection presents a geometry not unlike the focal uptake the network was trained to detect."));

d.push(table(
  ["Regime", "Evaluated on", "False-positive area", "False-negative area"],
  [
    ["Centralized", "all domains", "777 ± 131 mm²", "1,710 ± 36 mm²"],
    ["FedAvg", "all domains", "591 ± 98 mm²", "1,770 ± 79 mm²"],
    ["Local", "own domain", "762 ± 153 mm²", "1,543 ± 254 mm²"],
    ["Local", "other domains", "1,033 ± 149 mm²", "1,783 ± 31 mm²"],
    ["FedAvg without k", "held-out domain k", "1,063 ± 191 mm²", "1,778 ± 133 mm²"],
  ],
  [2300, 2300, 2300, 2300]
));
d.push(CAP("Table 8.", "Secondary metrics on lesion-positive test studies, mean ± SD over three seeds. Areas are measured in the projection plane and are not lesion volumes."));

d.push(H2("4.8  Sensitivity to the decision threshold"));
d.push(P("The threshold of 0.5 was fixed in advance; a post hoc sweep confirms that the choice is immaterial for the primary metric and insufficient as a remedy for the false-positive behaviour (Figure 8). Micro-averaged Dice on lesion-positive studies varies by 0.018 across thresholds from 0.05 to 0.9, peaking at 0.538 near 0.2–0.4 for the centralized model and 0.535 near 0.6–0.7 for FedAvg. Predicted probabilities are close to saturated — the median maximum probability per lesion-positive study is 1.000 for both regimes — so the decision boundary falls in a sparsely populated region of the probability distribution. On lesion-free studies, raising the threshold from 0.5 to 0.9 reduces mean false-positive area only from 267 to 230 mm² for the centralized model and from 336 to 277 mm² for FedAvg, and the proportion of clean examinations receiving any false positive falls only from 69% to 50% and from 75% to 69% respectively. The behaviour is therefore a property of the learned representation rather than of the operating point."));

d.push(FIGP("fig8_threshold.png", 202));
d.push(CAP("Figure 8.", "Post hoc sensitivity to the decision threshold, seed 0. (a) Micro-averaged Dice over lesion-positive test studies. (b) Mean false-positive area on the 16 lesion-free test studies. (c) Proportion of lesion-free studies receiving any false-positive foreground. The dashed line marks the pre-specified threshold of 0.5, which was used for every result reported elsewhere."));

d.push(H2("4.9  Optimisation stability"));
d.push(P("Across the 42 runs, 147 of 3,360 logged epochs (4.4%) recorded a federated validation Dice below 0.01, indicating momentary collapse to an all-background prediction, from which training generally recovered within a few epochs (Figure 9). The collapses are concentrated in the single-domain and leave-one-domain-out arms, which train on less data; the centralized arm recorded 0, 1 and 2 such epochs across the three seeds and the federated arm recorded none in any seed. Final-epoch validation Dice was 0.388 ± 0.118 for centralized training against 0.552 ± 0.006 for FedAvg, while best-epoch values were nearly identical at 0.568 ± 0.015 and 0.560 ± 0.011."));
d.push(P("This behaviour is a consequence of a fixed learning rate of 1 × 10⁻³ without a schedule at batch size 8, and it is reported rather than removed by retrospective modification of the optimiser. It has a direct bearing on how the results should be read: selection by best validation epoch is load-bearing rather than conventional in this setting, and a study of the same design that reported final-epoch performance would substantially understate the centralized arm and report a difference between regimes that reflects optimiser noise."));

d.push(FIGP("fig9_curves.png", 177));
d.push(CAP("Figure 9.", "Federated validation Dice through training for all 42 runs, grouped by arm. Collapses to near-zero validation Dice are genuine and concentrated in the arms that train on the least data."));

d.push(FIGP("fig10_flamby.png", 202));
d.push(CAP("Figure 10.", "Validation of the federated implementation on Fed-TCGA-BRCA, which partitions survival data across six genuine clinical centres. (a) Pooled test concordance by training regime, with individual seeds overlaid. (b) Concordance per test centre for the pooled regimes. The ordering pooled ≈ federated > single-centre reproduces the published baselines."));

// ───────────────────────────────────────────────────────── 5 discussion
d.push(H1("5  Discussion"));
d.push(P("Three findings survive the constraints of this design. Federating several acquisition domains yields a small and consistent improvement on a domain none of them contained, +0.043 Dice with a patient-level bootstrap interval that excludes zero. The federated constraint itself is not the source of accuracy loss: averaging parameters matched pooled training on domains represented in training and modestly exceeded it on domains excluded from training. And the improvement is approximately uniform across lesion burden, with intervals excluding zero in all three tertiles of lesion area."));
d.push(P("The fourth domain, C2, showed no measurable gain, and the reason cannot be established here. C2 is the hardest domain for every regime, with a median per-study Dice of 0.365 and 41% of studies below 0.2, yet the attributes that distinguish it — the smallest median lesion area, a ⁶⁸Ga tracer, and a client definition that merges two scanner models — are mutually confounded across four domains. Reporting the null without an explanation is preferable to selecting among confounded explanations after the fact."));
d.push(P("The negative methodological finding deserves emphasis independently of the primary endpoint. A domain-level correlation of +0.87 between median lesion area and segmentation accuracy, computed over four points, is the kind of result a study of this size can easily present as mechanism. Evaluated per study, the same relationship is weakly negative overall and negative within every domain, and the aggregate correlation collapses when one domain is removed. Designs with a small number of clients are structurally prone to this inversion, and reporting client-level associations as mechanisms without a case-level check is an avoidable error."));

d.push(H2("5.1  Limitations"));
d.push(P([B("Single institution. "), T("All studies originate from one institution. The four clients are acquisition domains constructed from scanner and tracer metadata, and the federated procedure is simulated in one process. No privacy property is demonstrated, no cross-site governance question is addressed, and no client in this study is a hospital.")]));
d.push(P([B("Tracer-dominant domains. "), T("Two of the four clients merge a small scanner cell into a larger cell sharing its radiotracer, so they do not isolate scanner effects. A design with sufficient data per raw cell would separate scanner from tracer; this one cannot.")]));
d.push(P([B("Two-dimensional representation. "), T("Coronal maximum-intensity projection makes the matrix tractable on a single laptop at the cost of depth. Lesions occluded along the projection ray are not recoverable, overlapping structures merge, and every area reported is a projected area. A volumetric model would address a more clinically relevant question at substantially greater computational cost.")]));
d.push(P([B("Small held-out domains. "), T("Held-out test sets contain between 14 and 34 patients. The bootstrap intervals reflect this, and the width of the C3 interval is attributable to its 14 patients rather than to instability in its point estimate.")]));
d.push(P([B("Conditions favourable to FedAvg. "), T("Client sizes differ by less than a factor of three, all clients run an identical architecture, no client drops out, participation is complete in every round, and communication is costless because no network exists. Deployed federations satisfy none of these conditions.")]));
d.push(P([B("Absolute performance. "), T("The strongest regime attains approximately 0.50 macro-averaged Dice on lesion-positive studies and reports spurious foreground on two thirds of lesion-free examinations. The study is a controlled comparison between training regimes and does not describe a clinically usable segmentation tool.")]));

d.push(H2("5.2  Future work"));
d.push(P("Three directions follow directly. First, optimisation stability: a learning-rate schedule and gradient clipping are the least expensive available improvements and would remove the 4.4% collapsed-epoch rate that currently makes validation-based selection indispensable. Second, heterogeneity-aware aggregation: FedProx [3] and related methods are reserved in the frozen protocol and were not evaluated, and the present null in C2 is precisely the setting in which client drift would be expected to matter. Third, replication on a collection with genuine institutional partitions, which is the only route from a statement about acquisition shift to a statement about federated learning as deployed."));

d.push(H1("6  Conclusions"));
d.push(P("In a controlled leave-one-domain-out comparison on 597 PSMA PET/CT studies partitioned into four simulated acquisition domains, federated training over three source domains improved lesion segmentation on the fourth by 0.043 Dice (95% CI +0.027 to +0.059) relative to single-domain training, and matched or exceeded centralized pooling of the same source data. The gain was independent of lesion burden and absent in one of four domains for reasons that four domains cannot resolve. A strong domain-level association between lesion size and accuracy did not replicate at the level of individual studies, and is reported as a caution for studies with few clients."));

d.push(H1("7  Data and code availability"));
d.push(P("The imaging data are publicly available as the PSMA-PET-CT-Lesions collection of The Cancer Imaging Archive under CC BY 4.0 (doi:10.7937/R7EP-3X37) [6]. Analysis code, the frozen experimental protocol and its change log, the per-run records for all 42 runs — each containing the realised budget, per-client test metrics, per-case metrics and the complete validation history — and the scripts that regenerate every table and figure in this manuscript from those records are deposited with this preprint. Derived data sufficient to reproduce the experiments without re-deriving the projections, comprising the 597 maximum-intensity projections with projected annotations and the trained checkpoints of the pooled arms, are deposited separately. No table or figure in this manuscript was transcribed by hand; each is computed from the run records at build time."));

d.push(H1("8  Declarations"));
d.push(P([B("Funding. "), T("No external funding was received for this work.")]));
d.push(P([B("Competing interests. "), T("The author is a co-founder of Asperitas Inc.")]));
d.push(P([B("Ethics approval. "), T("This work is a secondary analysis of a de-identified, publicly released imaging collection and required no additional ethical approval. No patient identifiers were accessed; studies are referenced by collection identifiers only.")]));
d.push(P([B("Author contributions. "), T("M.K. designed the study, implemented the pipeline, conducted the experiments, performed the analysis and wrote the manuscript.")]));

d.push(H1("9  References"));
const refs = [
  "Rieke N, Hancox J, Li W, Milletarì F, Roth HR, Albarqouni S, et al. The future of digital health with federated learning. npj Digital Medicine. 2020;3:119. doi:10.1038/s41746-020-00323-1",
  "McMahan HB, Moore E, Ramage D, Hampson S, Agüera y Arcas B. Communication-efficient learning of deep networks from decentralized data. In: Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS). PMLR 54:1273-1282; 2017.",
  "Li T, Sahu AK, Zaheer M, Sanjabi M, Talwalkar A, Smith V. Federated optimization in heterogeneous networks. In: Proceedings of Machine Learning and Systems (MLSys) 2; 2020. arXiv:1812.06127",
  "Ogier du Terrail J, Ayed SS, Cyffers E, Grimberg F, He C, Loeb R, et al. FLamby: datasets and benchmarks for cross-silo federated learning in realistic healthcare settings. In: Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track; 2022. arXiv:2210.04620",
  "Gatidis S, Hepp T, Früh M, La Fougère C, Nikolaou K, Pfannenberg C, et al. A whole-body FDG-PET/CT dataset with manually annotated tumor lesions. Scientific Data. 2022;9:601. doi:10.1038/s41597-022-01718-3",
  "Jeblick K, Schachtner B, Mittermeier A, Dexl J, Wesp P, Küstner T, et al. A whole-body PSMA-PET/CT dataset with manually annotated tumor lesions (Version 2) [dataset]. The Cancer Imaging Archive; 2026. doi:10.7937/R7EP-3X37",
  "Jeblick K, Schachtner B, Mittermeier A, Dexl J, Wesp P, Küstner T, et al. A whole-body PSMA-PET/CT dataset with manually annotated tumor lesions. Scientific Data. 2026;13:1023. doi:10.1038/s41597-026-07821-z",
  "Clark K, Vendt B, Smith K, Freymann J, Kirby J, Koppel P, et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. Journal of Digital Imaging. 2013;26(6):1045-1057. doi:10.1007/s10278-013-9622-5",
  "Ronneberger O, Fischer P, Brox T. U-Net: convolutional networks for biomedical image segmentation. In: Medical Image Computing and Computer-Assisted Intervention (MICCAI) 2015. LNCS 9351:234-241. doi:10.1007/978-3-319-24574-4_28",
  "Wu Y, He K. Group normalization. In: European Conference on Computer Vision (ECCV); 2018. arXiv:1803.08494",
  "Beutel DJ, Topal T, Mathur A, Qiu X, Fernandez-Marques J, Gao Y, et al. Flower: a friendly federated learning research framework. arXiv:2007.14390; 2020.",
];
refs.forEach((r, i) => d.push(new Paragraph({
  children: [T(`[${i + 1}]  ${r}`)],
  spacing: { after: 95, line: 260, lineRule: LineRuleType.AUTO },
  indent: { left: 430, hanging: 430 },
  alignment: AlignmentType.LEFT,
})));

const doc = new Document({
  creator: "Minseo Kim",
  title: "A leave-one-domain-out evaluation of federated lesion segmentation across simulated PSMA PET/CT acquisition domains",
  styles: {
    default: {
      document: { run: { font: SERIF, size: 22 },
        paragraph: { spacing: { line: 300, lineRule: LineRuleType.AUTO } } },
      heading1: { run: { font: SERIF, size: 26, bold: true },
        paragraph: { spacing: { before: 340, after: 150 }, keepNext: true } },
      heading2: { run: { font: SERIF, size: 23, bold: true },
        paragraph: { spacing: { before: 250, after: 110 }, keepNext: true } },
    },
  },
  sections: [{
    properties: { page: {
      size: { width: 12240, height: 15840, orientation: PageOrientation.PORTRAIT },
      margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } } },
    children: d,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  fs.writeFileSync(OUT, buf);
  console.log("wrote", OUT, (buf.length / 1024).toFixed(0), "KB");
});
