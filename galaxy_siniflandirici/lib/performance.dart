
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

import 'galaxy_config.dart';

class PerformanceScreen extends StatefulWidget {
  final List<String> classNames;

  const PerformanceScreen({
    super.key,
    required this.classNames,
  });

  @override
  State<PerformanceScreen> createState() =>
      _PerformanceScreenState();
}

class _PerformanceScreenState
    extends State<PerformanceScreen> {
  Map<String, dynamic>? metrics;
  String? error;
  bool loading = true;

  final Color cardColor = const Color(0xFF141C30);

  @override
  void initState() {
    super.initState();
    fetchMetrics();
  }

  Future<void> fetchMetrics() async {
    setState(() {
      loading = true;
      error = null;
    });

    try {
      final response = await http.get(
        Uri.parse(GalaxyConfig.metricsUrl),
      ).timeout(const Duration(seconds: 30));

      if (response.statusCode != 200) {
        throw Exception('Performans verileri alınamadı');
      }

      final data = jsonDecode(response.body);

      if (!mounted) return;

      setState(() {
        metrics = Map<String, dynamic>.from(data);
        loading = false;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        error = e.toString();
        loading = false;
      });
    }
  }

  double metricValue(String key) {
    return ((metrics?[key] as num?) ?? 0).toDouble();
  }

  Widget sectionTitle(String title) {
    return Padding(
      padding: const EdgeInsets.only(
        top: 24,
        bottom: 16,
      ),
      child: Text(
        title,
        style: const TextStyle(
          fontSize: 22,
          fontWeight: FontWeight.bold,
        ),
      ),
    );
  }

  Widget metricCard(String title, String key) {
    final value = metricValue(key);

    return Card(
      color: cardColor,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Text(
              title,
              textAlign: TextAlign.center,
            ),

            const SizedBox(height: 10),

            Text(
              '%${(value * 100).toStringAsFixed(2)}',
              style: const TextStyle(
                fontSize: 26,
                fontWeight: FontWeight.bold,
                color: Colors.greenAccent,
              ),
            ),

            const SizedBox(height: 12),

            LinearProgressIndicator(
              value: value.clamp(0.0, 1.0).toDouble(),
              color: Colors.greenAccent,
              minHeight: 7,
            ),
          ],
        ),
      ),
    );
  }

  Widget comparisonBar(
    String name,
    double value,
    Color color,
  ) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 10),
      child: Column(
        children: [
          Row(
            mainAxisAlignment: MainAxisAlignment.spaceBetween,
            children: [
              Text(name),
              Text('%${value.toStringAsFixed(2)}'),
            ],
          ),

          const SizedBox(height: 6),

          LinearProgressIndicator(
            value: (value / 100).clamp(0.0, 1.0).toDouble(),
            color: color,
            backgroundColor: Colors.white10,
            minHeight: 9,
          ),
        ],
      ),
    );
  }

  Widget comparisonGroup(
    String title,
    String key,
    double dummy,
    double v1,
  ) {
    return Card(
      color: cardColor,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              title,
              style: const TextStyle(
                fontSize: 18,
                fontWeight: FontWeight.bold,
              ),
            ),

            const SizedBox(height: 16),

            comparisonBar(
              'DummyClassifier',
              dummy,
              Colors.grey,
            ),

            comparisonBar(
              'CNN V1',
              v1,
              Colors.blueAccent,
            ),

            comparisonBar(
              'CNN V2',
              metricValue(key) * 100,
              Colors.greenAccent,
            ),
          ],
        ),
      ),
    );
  }

  Widget confusionMatrix() {
    final matrix = (metrics!['confusion_matrix'] as List)
        .map((row) => List<int>.from(row))
        .toList();

    int maxValue = 1;

    for (final row in matrix) {
      for (final value in row) {
        if (value > maxValue) {
          maxValue = value;
        }
      }
    }

    return Card(
      color: cardColor,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Column(
            children: [
              const Text('Tahmin Edilen Sınıf'),

              const SizedBox(height: 12),

              Row(
                children: [
                  const SizedBox(width: 32),

                  ...List.generate(
                    matrix.length,
                    (i) => SizedBox(
                      width: 42,
                      height: 30,
                      child: Center(child: Text('$i')),
                    ),
                  ),
                ],
              ),

              ...List.generate(matrix.length, (i) {
                return Row(
                  children: [
                    SizedBox(
                      width: 32,
                      child: Center(child: Text('$i')),
                    ),

                    ...List.generate(matrix[i].length, (j) {
                      final value = matrix[i][j];
                      final intensity = value / maxValue;

                      return Tooltip(
                        message:
                            'Gerçek: ${widget.classNames[i]}\n'
                            'Tahmin: ${widget.classNames[j]}\n'
                            'Adet: $value',
                        child: Container(
                          width: 40,
                          height: 40,
                          margin: const EdgeInsets.all(1),
                          alignment: Alignment.center,
                          decoration: BoxDecoration(
                            color: Color.lerp(
                              const Color(0xFF20283D),
                              i == j
                                  ? Colors.green
                                  : Colors.deepPurpleAccent,
                              intensity,
                            ),
                            borderRadius: BorderRadius.circular(4),
                          ),
                          child: Text(
                            '$value',
                            style: const TextStyle(fontSize: 11),
                          ),
                        ),
                      );
                    }),
                  ],
                );
              }),

              const SizedBox(height: 16),

              const Text('Satırlar: Gerçek sınıflar'),
              const Text('Sütunlar: Tahmin edilen sınıflar'),
            ],
          ),
        ),
      ),
    );
  }

  Widget classPerformance() {
    final rawReport = metrics?['classification_report'];

    if (rawReport is! Map) {
      return const Text(
        'Sınıf bazlı performans verileri bulunamadı.',
      );
    }

    return Column(
      children: List.generate(widget.classNames.length, (i) {
        final row = rawReport['$i'];

        if (row is! Map) {
          return const SizedBox.shrink();
        }

        final precision =
            ((row['precision'] as num?) ?? 0).toDouble();

        final recall =
            ((row['recall'] as num?) ?? 0).toDouble();

        final f1 =
            ((row['f1-score'] as num?) ?? 0).toDouble();

        final support =
            ((row['support'] as num?) ?? 0).toInt();

        return Card(
          color: cardColor,
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  '$i — ${widget.classNames[i]}',
                  style: const TextStyle(
                    fontSize: 16,
                    fontWeight: FontWeight.bold,
                  ),
                ),

                const SizedBox(height: 8),

                Text(
                  'Test görüntüsü: $support',
                  style: const TextStyle(color: Colors.grey),
                ),

                const SizedBox(height: 12),

                comparisonBar(
                  'Precision',
                  precision * 100,
                  Colors.blueAccent,
                ),

                comparisonBar(
                  'Recall',
                  recall * 100,
                  Colors.orangeAccent,
                ),

                comparisonBar(
                  'F1-Score',
                  f1 * 100,
                  Colors.greenAccent,
                ),

                if (f1 == 0)
                  const Text(
                    'Bu sınıfta doğru sınıflandırma '
                    'başarısı elde edilememiştir.',
                    style: TextStyle(
                      color: Colors.orangeAccent,
                    ),
                  ),
              ],
            ),
          ),
        );
      }),
    );
  }

  Widget classLegend() {
    return Card(
      color: cardColor,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: List.generate(
            widget.classNames.length,
            (i) => Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: Text('$i — ${widget.classNames[i]}'),
            ),
          ),
        ),
      ),
    );
  }

  Widget limitations() {
    return Card(
      color: cardColor,
      child: const Padding(
        padding: EdgeInsets.all(18),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Icon(
              Icons.info_outline,
              color: Colors.orangeAccent,
              size: 30,
            ),

            SizedBox(height: 12),

            Text(
              'Modelin Sınırlılıkları',
              style: TextStyle(
                fontSize: 20,
                fontWeight: FontWeight.bold,
              ),
            ),

            SizedBox(height: 12),

            Text(
              '• Veri setinde sınıf dengesizliği bulunmaktadır.\n\n'
              '• 5 numaralı sınıfta yalnızca 17 görüntü vardır.\n\n'
              '• Görüntüler 69 × 69 piksel boyutunda işlenmektedir.\n\n'
              '• Model, Galaxy10 SDSS veri setindeki 10 galaksi '
              'sınıfını tanımak üzere eğitilmiştir.\n\n'
              '• Farklı teleskoplardan gelen görüntülerde '
              'başarı oranı değişebilir.\n\n'
              '• Model tahminleri kesin astronomik '
              'sınıflandırma garantisi vermez.',
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Model Performansı'),
        centerTitle: true,
        actions: [
          IconButton(
            onPressed: loading ? null : fetchMetrics,
            icon: const Icon(Icons.refresh),
            tooltip: 'Verileri Yenile',
          ),
        ],
      ),

      body: loading
          ? const Center(
              child: CircularProgressIndicator(),
            )
          : error != null
              ? Center(
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Column(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        const Icon(
                          Icons.cloud_off,
                          size: 60,
                          color: Colors.redAccent,
                        ),

                        const SizedBox(height: 16),

                        Text(
                          error!,
                          textAlign: TextAlign.center,
                        ),

                        const SizedBox(height: 16),

                        FilledButton.icon(
                          onPressed: fetchMetrics,
                          icon: const Icon(Icons.refresh),
                          label: const Text('Tekrar Dene'),
                        ),
                      ],
                    ),
                  ),
                )
              : Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(
                      maxWidth: 850,
                    ),
                    child: ListView(
                      padding: const EdgeInsets.all(20),
                      children: [
                        const Icon(
                          Icons.analytics,
                          size: 48,
                          color: Colors.deepPurpleAccent,
                        ),

                        const SizedBox(height: 12),

                        const Text(
                          'CNN V2 Model Performansı',
                          textAlign: TextAlign.center,
                          style: TextStyle(
                            fontSize: 26,
                            fontWeight: FontWeight.bold,
                          ),
                        ),

                        const SizedBox(height: 8),

                        const Text(
                          'Galaxy10 SDSS • Bağımsız Test Kümesi',
                          textAlign: TextAlign.center,
                        ),

                        const SizedBox(height: 8),

                        const Text(
                          '10 sınıf • 21.785 toplam görüntü',
                          textAlign: TextAlign.center,
                          style: TextStyle(color: Colors.grey),
                        ),

                        const SizedBox(height: 20),

                        GridView.count(
                          crossAxisCount: 2,
                          shrinkWrap: true,
                          physics:
                              const NeverScrollableScrollPhysics(),
                          childAspectRatio: 1.2,
                          children: [
                            metricCard('Accuracy', 'accuracy'),
                            metricCard('Precision', 'precision'),
                            metricCard('Recall', 'recall'),
                            metricCard('Macro F1', 'f1_score'),
                          ],
                        ),

                        const SizedBox(height: 12),

                        const Text(
                          'Precision, Recall ve F1 değerleri '
                          'Macro Average yöntemiyle hesaplanmıştır.',
                          textAlign: TextAlign.center,
                          style: TextStyle(color: Colors.grey),
                        ),

                        sectionTitle('Model Karşılaştırması'),

                        comparisonGroup(
                          'Accuracy',
                          'accuracy',
                          32.12,
                          72.33,
                        ),

                        comparisonGroup(
                          'Precision',
                          'precision',
                          3.21,
                          53.40,
                        ),

                        comparisonGroup(
                          'Recall',
                          'recall',
                          10.00,
                          53.22,
                        ),

                        comparisonGroup(
                          'Macro F1',
                          'f1_score',
                          4.86,
                          52.41,
                        ),

                        sectionTitle('Karışıklık Matrisi'),

                        confusionMatrix(),

                        const SizedBox(height: 12),

                        const Text(
                          'Köşegen üzerindeki değerler doğru '
                          'tahminleri, diğer değerler yanlış '
                          'sınıflandırmaları gösterir.',
                        ),

                        sectionTitle('Galaksi Sınıfları'),

                        classLegend(),

                        sectionTitle('Sınıf Bazlı Performans'),

                        classPerformance(),

                        const SizedBox(height: 24),

                        limitations(),

                        const SizedBox(height: 20),

                        const Text(
                          'Galaxy AI • BILM321 Makine Öğrenmesi Projesi',
                          textAlign: TextAlign.center,
                          style: TextStyle(
                            color: Colors.grey,
                            fontSize: 12,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
    );
  }
}
