
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;

import 'performance.dart';
import 'galaxy_config.dart';

const List<String> galaxyClasses = [
  'Sarmal kolsuz disk galaksi (Merceksi adayı)',
  'Tamamen yuvarlak düzgün galaksi (Eliptik adayı)',
  'Orta yuvarlaklıkta düzgün galaksi (Eliptik adayı)',
  'Puro biçimli düzgün galaksi (Eliptik adayı)',
  'Yuvarlak merkezi şişkinlikli disk galaksi',
  'Kutu biçimli merkezi şişkinlikli disk galaksi',
  'Merkezi şişkinliği olmayan disk galaksi',
  'Sıkı kollu sarmal galaksi',
  'Orta açıklıkta kollu sarmal galaksi',
  'Gevşek kollu sarmal galaksi',
];

void main() {
  runApp(const GalaxyApp());
}

class GalaxyApp extends StatelessWidget {
  const GalaxyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Galaxy AI',
      theme: ThemeData(
        brightness: Brightness.dark,
        scaffoldBackgroundColor: const Color(0xFF080D1C),
        colorSchemeSeed: Colors.deepPurple,
        useMaterial3: true,
      ),
      home: const GalaxyScreen(),
    );
  }
}

class GalaxyScreen extends StatefulWidget {
  const GalaxyScreen({super.key});

  @override
  State<GalaxyScreen> createState() => _GalaxyScreenState();
}

class _GalaxyScreenState extends State<GalaxyScreen> {
  Uint8List? imageBytes;
  String imageName = 'galaxy.png';

  int? predictedClass;
  double confidence = 0;
  List<double> probabilities = [];

  bool loading = false;
  String? error;

  final ImagePicker picker = ImagePicker();

  Future<void> pickImage() async {
    try {
      final image = await picker.pickImage(
        source: ImageSource.gallery,
      );

      if (image == null) return;

      final bytes = await image.readAsBytes();

      if (!mounted) return;

      setState(() {
        imageBytes = bytes;
        imageName = image.name;
        predictedClass = null;
        confidence = 0;
        probabilities = [];
        error = null;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        error = 'Görüntü seçilemedi: $e';
      });
    }
  }

  Future<void> predictGalaxy() async {
    if (imageBytes == null || loading) return;

    setState(() {
      loading = true;
      error = null;
      predictedClass = null;
      probabilities = [];
      confidence = 0;
    });

    try {
      final uri = Uri.parse(GalaxyConfig.predictUrl);

      final request = http.MultipartRequest('POST', uri);

      request.files.add(
        http.MultipartFile.fromBytes(
          'file',
          imageBytes!,
          filename: imageName,
        ),
      );

      final response = await request.send().timeout(
        const Duration(seconds: 30),
      );

      final body = await response.stream.bytesToString().timeout(
        const Duration(seconds: 30),
      );

      if (response.statusCode != 200) {
        throw Exception(body);
      }

      final data = jsonDecode(body);

      final classId = data['class_id'] as int;

      final scores = (data['probabilities'] as List)
          .map((e) => (e as num).toDouble())
          .toList();

      if (classId < 0 ||
          classId >= galaxyClasses.length ||
          scores.length != galaxyClasses.length) {
        throw Exception('Geçersiz model yanıtı');
      }

      if (!mounted) return;

      setState(() {
        predictedClass = classId;
        confidence = (data['confidence'] as num).toDouble();
        probabilities = scores;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        error = 'Analiz başarısız: $e';
      });
    } finally {
      if (mounted) {
        setState(() {
          loading = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Galaxy AI'),
        centerTitle: true,
        backgroundColor: const Color(0xFF080D1C),
        actions: [
          IconButton(
            icon: const Icon(Icons.bar_chart),
            tooltip: 'Model Performansı',
            onPressed: () {
              Navigator.push(
                context,
                MaterialPageRoute(
                  builder: (context) => PerformanceScreen(
                    classNames: galaxyClasses,
                  ),
                ),
              );
            },
          ),
        ],
      ),
      body: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 700),
          child: ListView(
            padding: const EdgeInsets.all(20),
            children: [
              const Icon(
                Icons.auto_awesome,
                size: 45,
                color: Colors.deepPurpleAccent,
              ),

              const SizedBox(height: 12),

              const Text(
                'Galaksi Sınıflandırma',
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontSize: 28,
                  fontWeight: FontWeight.bold,
                ),
              ),

              const SizedBox(height: 8),

              const Text(
                'Yapay zekâ ile evreni keşfet',
                textAlign: TextAlign.center,
                style: TextStyle(color: Colors.grey),
              ),

              const SizedBox(height: 12),

              const Center(
                child: Chip(
                  avatar: Icon(
                    Icons.psychology,
                    color: Colors.greenAccent,
                  ),
                  label: Text('CNN V2 • 10 Galaksi Sınıfı'),
                ),
              ),

              const SizedBox(height: 24),

              Container(
                height: 280,
                decoration: BoxDecoration(
                  color: const Color(0xFF141C30),
                  borderRadius: BorderRadius.circular(20),
                ),
                clipBehavior: Clip.antiAlias,
                child: imageBytes == null
                    ? const Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(
                            Icons.image_search,
                            size: 65,
                            color: Colors.deepPurpleAccent,
                          ),
                          SizedBox(height: 12),
                          Text('Bir galaksi görüntüsü seç'),
                        ],
                      )
                    : Image.memory(
                        imageBytes!,
                        fit: BoxFit.contain,
                      ),
              ),

              const SizedBox(height: 20),

              OutlinedButton.icon(
                onPressed: loading ? null : pickImage,
                icon: const Icon(Icons.image),
                label: const Text('Görüntü Seç'),
              ),

              const SizedBox(height: 12),

              FilledButton.icon(
                onPressed: loading || imageBytes == null
                    ? null
                    : predictGalaxy,
                icon: const Icon(Icons.psychology),
                label: const Text('Galaksiyi Analiz Et'),
              ),

              const SizedBox(height: 24),

              if (loading)
                const Center(
                  child: Column(
                    children: [
                      CircularProgressIndicator(),
                      SizedBox(height: 16),
                      Text('Galaksi analiz ediliyor...'),
                    ],
                  ),
                ),

              if (error != null)
                Card(
                  color: Colors.red.withOpacity(0.15),
                  child: Padding(
                    padding: const EdgeInsets.all(16),
                    child: Text(
                      error!,
                      style: const TextStyle(
                        color: Colors.redAccent,
                      ),
                    ),
                  ),
                ),

              if (predictedClass != null) ...[
                Card(
                  color: const Color(0xFF141C30),
                  child: Padding(
                    padding: const EdgeInsets.all(20),
                    child: Column(
                      children: [
                        const Icon(
                          Icons.auto_awesome,
                          size: 35,
                          color: Colors.greenAccent,
                        ),

                        const SizedBox(height: 12),

                        const Text('ANALİZ SONUCU'),

                        const SizedBox(height: 12),

                        Text(
                          galaxyClasses[predictedClass!],
                          textAlign: TextAlign.center,
                          style: const TextStyle(
                            fontSize: 26,
                            fontWeight: FontWeight.bold,
                          ),
                        ),

                        const SizedBox(height: 8),

                        Text('Sınıf ID: $predictedClass'),

                        const SizedBox(height: 16),

                        Text(
                          'Güven skoru: '
                          '%${confidence.toStringAsFixed(2)}',
                          style: const TextStyle(
                            color: Colors.greenAccent,
                            fontSize: 22,
                          ),
                        ),

                        const SizedBox(height: 12),

                        LinearProgressIndicator(
                          value: (confidence / 100)
                              .clamp(0.0, 1.0)
                              .toDouble(),
                          color: Colors.greenAccent,
                          minHeight: 8,
                        ),

                        const SizedBox(height: 12),

                        const Text(
                          'Güven skoru modelin tahmin '
                          'olasılığıdır; kesin doğruluk '
                          'garantisi değildir.',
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

                const SizedBox(height: 24),

                const Text(
                  'Sınıf Olasılıkları',
                  style: TextStyle(
                    fontSize: 22,
                    fontWeight: FontWeight.bold,
                  ),
                ),

                const SizedBox(height: 16),

                ...List.generate(
                  probabilities.length,
                  (index) => Padding(
                    padding: const EdgeInsets.only(bottom: 16),
                    child: Column(
                      children: [
                        Row(
                          children: [
                            Expanded(
                              child: Text(galaxyClasses[index]),
                            ),
                            const SizedBox(width: 8),
                            Text(
                              '%${(probabilities[index] * 100).toStringAsFixed(2)}',
                            ),
                          ],
                        ),

                        const SizedBox(height: 8),

                        LinearProgressIndicator(
                          value: probabilities[index]
                              .clamp(0.0, 1.0)
                              .toDouble(),
                          minHeight: 7,
                          color: index == predictedClass
                              ? Colors.greenAccent
                              : Colors.deepPurpleAccent,
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
