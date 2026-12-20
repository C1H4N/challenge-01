# Bağımsız vuruş kayıtları

Her CSV tek bir vuruşun yaklaşık 1,4 saniyelik altı eksenli IMU kaydıdır. Sütunlar `ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps` sırasındadır. Örnekleme hızı yaklaşık 1136 Hz'dir.

[Etiketler](etiketler.csv) dosyası 80 kayıt içerir. Her sınıfta 001–010 numaralı dosyalar A kurulumuna, 011–020 numaralılar B kurulumuna aittir. Gerçek sınıf, kayıt sırasında kullanıcıya gösterilen hedeftir. Model girdisi yalnızca sayısal sensör verisinden hesaplanır.

İki test oturumu da eğitimden ve TIDL nicemlemesinden ayrı tutuldu. Değerlendirme betiği her kayıtta vuruşu kendisi arar. Canlı akışın çift tetikleme kontrolü için aynı kayıtlar ayrıca oynatıldı. Bu oynatma, bağımsız bir canlı saha testi sayılmaz.
