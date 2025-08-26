import cv2  # OpenCV kütüphanesi (görüntü işleme için)
import cvzone  # Görüntü üzerine kolay overlay eklemek için (PNG vs.)
from cvzone.HandTrackingModule import HandDetector  # CvZone'dan el tespiti için modül
import time  # Zaman ölçümleri için (geri sayım vs.)

# Kamerayı başlatıyoruz (0: varsayılan webcam)
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Genişlik: 640 piksel
cap.set(4, 480)  # Yükseklik: 480 piksel

# El tespit edici oluşturuyoruz (maksimum 1 el algılansın)
detector = HandDetector(maxHands=1)

# Oyunun durum değişkenleri
timer = 0  # Sayaç (geri sayım için)
stateResult = False  # Hamle sonucu hesaplandı mı?
startGame = False  # Oyun başladı mı?
scores = [0, 0]  # [AI skoru, Oyuncu skoru]

# ===== Markov Chain Yapısı =====
# Hamleleri sayılarla temsil ediyoruz: 1: Taş, 2: Kağıt, 3: Makas
import numpy as np
# Geçiş matrisini oluştur (3x3) ve her geçişi 1 ile başlat (Laplace smoothing)
transition_counts = np.ones((3, 3), dtype=np.int32)
last_player_move = None  # Oyuncunun son hamlesi (başta yok)

# --- Markov tahmin fonksiyonları ---
def markov_predict_next(last_move):
    """Son oyuncu hamlesine göre bir sonraki hamleyi tahmin et."""
    if last_move is None:
        # Eğer geçmiş veri yoksa, en çok görülen hamleyi tahmin et
        col_totals = transition_counts.sum(axis=0)
        return int(np.argmax(col_totals)) + 1  # En sık görülen sütunun indexini döndür (+1 çünkü index 0'dan başlar)
    i = last_move - 1  # Hamleyi indexe çevir
    row = transition_counts[i]  # İlgili satırı al
    return int(np.argmax(row)) + 1  # En yüksek sayıya sahip sütun indexi (+1 ile hamleye çevir)

def markov_update(prev_move, curr_move):
    """Geçiş sayacını güncelle."""
    if prev_move is None or curr_move is None:
        return  # Eğer biri boşsa güncelleme yapma
    i, j = prev_move - 1, curr_move - 1  # Hamleleri indexe çevir
    transition_counts[i, j] += 1  # Geçiş matrisinde sayıyı artır

def move_that_beats(move):
    """Verilen hamleyi yenen hamleyi döndür."""
    return {1: 2, 2: 3, 3: 1}[move]  # Taş (1) → Kağıt (2), Kağıt (2) → Makas (3), Makas (3) → Taş (1)

# --- Ana oyun döngüsü ---
while True:
    imgBG = cv2.imread("Resources/BG.png")  # Arka plan resmi yükle
    success, img = cap.read()  # Kameradan görüntü al

    # Kameradan alınan görüntüyü yeniden boyutlandır
    imgScaled = cv2.resize(img, (0, 0), None, 0.875, 0.875)
    imgScaled = imgScaled[:, 80:480]  # Genişlikten kırp (kenarlardan kes)

    # Elleri bul (HandDetector kullanarak)
    hands, img = detector.findHands(imgScaled)  # (Çizim ile birlikte)

    if startGame:

        if stateResult is False:
            # Sayaç: başlangıç zamanından bu ana kadar geçen süre
            timer = time.time() - initialTime
            # Ekrana geri sayımı yaz (3,2,1)
            cv2.putText(imgBG, str(int(timer)), (605, 435), cv2.FONT_HERSHEY_PLAIN, 6, (255, 0, 255), 4)

            if timer > 3:  # 3 saniye dolunca hamleleri değerlendir
                stateResult = True
                timer = 0

                if hands:  # Eğer el algılandıysa
                    playerMove = None
                    hand = hands[0]  # İlk (ve tek) eli al
                    fingers = detector.fingersUp(hand)  # Açık parmak durumlarını al
                    # Parmak kombinasyonlarına göre hamle belirle
                    if fingers == [0, 0, 0, 0, 0]:
                        playerMove = 1  # Taş
                    if fingers == [1, 1, 1, 1, 1]:
                        playerMove = 2  # Kağıt
                    if fingers == [0, 1, 1, 0, 0]:
                        playerMove = 3  # Makas

                    # Markov Chain ile oyuncunun sonraki hamlesini tahmin et
                    predicted_player = markov_predict_next(last_player_move)
                    ai_move = move_that_beats(predicted_player)  # AI kazanacak hamleyi seç
                    imgAI = cv2.imread(f'Resources/{ai_move}.png', cv2.IMREAD_UNCHANGED)  # AI'nın hamlesi PNG olarak

                    # Konsola bilgi yazdır
                    print("\n=== Markov Chain Tahmini ===")
                    print("Transition Counts:")
                    print(transition_counts)
                    print(f"Son hamle: {last_player_move}, AI'nın tahmini hamlesi: {ai_move}")

                    # AI'nın hamlesini ekrana ekle
                    imgBG = cvzone.overlayPNG(imgBG, imgAI, (149, 310))

                    # Markov geçiş matrisini güncelle
                    markov_update(last_player_move, playerMove)
                    last_player_move = playerMove  # Son hamleyi güncelle

                    # Oyuncu kazanırsa skor artır
                    if (playerMove == 1 and ai_move == 3) or \
                            (playerMove == 2 and ai_move == 1) or \
                            (playerMove == 3 and ai_move == 2):
                        scores[1] += 1

                    # AI kazanırsa skor artır
                    if (playerMove == 3 and ai_move == 1) or \
                            (playerMove == 1 and ai_move == 2) or \
                            (playerMove == 2 and ai_move == 3):
                        scores[0] += 1

    # Kameradan gelen görüntüyü arka plana yerleştir
    imgBG[234:654, 795:1195] = imgScaled

    # Eğer sonuç hesaplandıysa AI'nın hamlesini tekrar göster
    if stateResult:
        imgBG = cvzone.overlayPNG(imgBG, imgAI, (149, 310))

    # Skorları ekrana yaz
    cv2.putText(imgBG, str(scores[0]), (410, 215), cv2.FONT_HERSHEY_PLAIN, 4, (255, 255, 255), 6)
    cv2.putText(imgBG, str(scores[1]), (1112, 215), cv2.FONT_HERSHEY_PLAIN, 4, (255, 255, 255), 6)

    # Görüntüyü göster
    cv2.imshow("BG", imgBG)

    # Klavye kontrolü
    key = cv2.waitKey(1)
    if key in [ord('s'), ord('S')]:  # 's' tuşuna basılırsa oyun başlasın
        startGame = True
        initialTime = time.time()  # Başlangıç zamanını al
        stateResult = False  # Yeni tur başlasın
